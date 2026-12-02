"""Run the matched Pak V588 versus measured-replay U-Net comparison."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest,sha256
import json
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from kernel import new_model,update,quantized,paired_d4,integer_confusion,summarize_confusion,tree_digest
from native_readout_d4 import label_parities,native_readout_d4_label

HOME=Path(__file__).resolve().parent
P=HOME/'UTILITY_4992.json'
ARMS=('real_D4','V588_AB')
SEEDS=(42,123,456)


def sha(path):
    with path.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def pix(x):return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def read(p):return json.loads(p.read_text('utf-8'))


def contract():
    r=read(P)
    assert r['updates']==4992 and len(r['fit'])==104 and len(r['dev'])==548
    assert len({tuple(x['key']) for x in r['fit']})==104
    assert len({tuple(x['key']) for x in r['dev']})==548
    assert set(r['arms'])==set(ARMS)
    assert {p['key'][1] for p in r['dev']}==set(range(623,760))
    assert max(p['key'][1] for p in r['fit'])<623
    assert set(r['schedules'])==set(map(str,SEEDS))
    slots=Counter((i,k) for i in range(104) for k in (None,0,1))
    for s in map(str,SEEDS):
        assert len(r['schedules'][s])==16 and [tree_digest(e) for e in r['schedules'][s]]==r['schedule_hashes'][s]
        for e in r['schedules'][s]:
            assert len(e)==312 and all(0<=x['view']<8 for x in e)
            assert Counter((x['fit_index'],x['draw']) for x in e)==slots
            views={(x['fit_index'],x['draw']):x['view'] for x in e}
            assert all(views[i,0]!=views[i,1] for i in range(104))
    for f,h in r['members'].items():
        p=(HOME/f).resolve()
        assert HOME in p.parents and sha(p)==h
    return r


def absolute(folder,p):
    q=Path(p)
    if q.is_absolute():raise ValueError('Use names relative to the data-map file.')
    return (folder/q).resolve()


def file_at(folder,v,k,h):
    q=absolute(folder,v[k])
    if sha(q)!=h:raise ValueError(f'{v["key"]}: wrong {k} file')
    return q


def native(p,mask=False):
    with Image.open(p) as f:
        x=np.asarray(f if mask else f.convert('L')).copy()
    assert x.shape==(1024,1024) and x.dtype==np.uint8 and (not mask or x.max()<8)
    return x


def generated(folder,p,h):
    q=absolute(folder,p)
    if q.suffix=='.npz':
        with np.load(q,allow_pickle=False) as z:x=z['native_image'].copy()
    else:x=native(q)
    if x.shape!=(1024,1024) or x.dtype!=np.uint8 or pix(x)!=h:
        raise ValueError('Expected the exact native draw A or B.')
    return x


def resize(x,device):
    z=torch.from_numpy(x).to(device)[None,None].float()/255
    return F.interpolate(quantized(z),size=(512,512),mode='bilinear',align_corners=False,antialias=True).contiguous()


def load_fit(r,location,arm,device,check_only=False):
    source=read(location)['fit'];root=location.resolve().parent
    assert len(source)==104
    before=torch.zeros(8,dtype=torch.int64)
    real=[];bank=[[],[]]
    for p,m in zip(source,r['fit'],strict=True):
        assert p['key']==m['key']
        path=file_at(root,p,'mask',m['mask_sha256'])
        y=native(path,True);assert pix(y)==m['label_pixels_sha256']
        par=label_parities(torch.from_numpy(y).to(device)[None])
        if p.get('real_cache'):
            cache=file_at(root,p,'real_cache',m['real_cache_sha256'])
            with np.load(cache,allow_pickle=False) as z:
                x=torch.from_numpy(z['image'].copy()).to(device)[None,None]
                q=torch.from_numpy(z['mask'].copy()).to(device)[None]
        else:
            im=native(file_at(root,p,'real',m['real_CT_sha256']))
            if device=='cpu':
                raise ValueError('Use the original float AA512 cache for exact CPU checks.')
            x=resize(im,device);q=par[0]
        assert x.shape==(1,1,512,512) and x.dtype==torch.float32 and torch.equal(q,par[0])
        if tree_digest((x,q))!=m['real_pair_digest']:
            raise ValueError('AA512 float cache differs on this stack; use the original exact cache.')
        before+=torch.bincount(q.cpu().long().flatten(),minlength=8)
        if not check_only:real.append((x,q,par))
        if arm=='V588_AB':
            for j,which in enumerate(('A','B')):
                v=generated(root,p[which],m['draw_pixels'][j])
                if not check_only:bank[j].append((resize(v,device),q,par))
    assert before.tolist()==r['class_counts']
    return real,(real,real) if arm=='real_D4' else tuple(bank)


def settings(r,seed):
    return dict(seed=seed,**r['optimizer_and_loss'])


def fixture(r):
    torch.set_num_threads(1)
    for s in SEEDS:
        n=settings(r,s);model,opt,loss=new_model(n,'cpu')
        assert tree_digest(model.state_dict())==r['init'][str(s)]
        assert tree_digest(opt.state_dict())==r['empty'][str(s)]
    gt=(torch.arange(128**2).reshape(1,128,128)*3+torch.arange(128)%7)%8
    gt=gt.byte();par=label_parities(gt)
    for k in range(8):
        z=gt.flip(-1) if k>=4 else gt
        assert torch.equal(native_readout_d4_label(par,k),z.rot90(k%4,(-2,-1))[...,::2,::2])
    x,y=paired_d4(par[0][:,None].float()/8,par[0],2)
    val=update(n,model,opt,loss,x,native_readout_d4_label(par,2).long(),1)
    assert torch.isfinite(val) and all(int(v['step'])==1 for v in opt.state.values())
    table=summarize_confusion(integer_confusion(y.long(),y.long()).cpu().tolist())
    assert table['five_oil_IoU']==table['macro8_IoU']==1.
    print('Fixtures: three original U initializations, eight exact label views, 1 synthetic CPU update and integer IoU.')


def configure():
    if not torch.cuda.is_available():raise RuntimeError('The fixed benchmark requires CUDA.')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False


def train(r,loc,out,arm,seed,limit):
    configure();device='cuda'
    out=out.resolve()
    if HOME not in out.parents:raise ValueError('Output directory must be inside the extracted benchmark.')
    out.mkdir(parents=True,exist_ok=True)
    path=out/'U.pt';stamp=out/'binding.json'
    n=settings(r,seed);m,o,fn=new_model(n,device)
    assert tree_digest(m.state_dict())==r['init'][str(seed)] and tree_digest(o.state_dict())==r['empty'][str(seed)]
    ident=dict(contract=sha(P),input_map=sha(loc),arm=arm,seed=seed)
    j=0;ev=[a for x in r['schedules'][str(seed)] for a in x]
    if stamp.exists():
        if read(stamp)!=ident or not path.exists():raise ValueError('Output directory is already bound to another run.')
        q=torch.load(path,weights_only=True,map_location='cpu')
        assert q['identity']==ident
        j=q['step'];m.load_state_dict(q['model']);o.load_state_dict(q['optimizer'])
        if q['step']>=limit:raise ValueError('These steps have already been executed.')
        torch.set_rng_state(q['cpu']);torch.cuda.set_rng_state(q['cuda']);del q
    else:
        assert not path.exists()
    real,bank=load_fit(r,loc,arm,device);m.train()
    if not stamp.exists():
        with stamp.open('x',encoding='utf-8') as f:json.dump(ident,f)
    while j<limit:
        a=ev[j];i=a['fit_index'];p=real[i] if a['kind']=='fit' else bank[a['draw']][i]
        x,_=paired_d4(p[0],p[1],a['view']);y=native_readout_d4_label(p[2],a['view']).long()
        update(n,m,o,fn,x,y,j+1);j+=1
        if j in (2,limit) or j%312==0:
            t=path.with_suffix('.partial')
            with t.open('xb') as f:
                torch.save(dict(identity=ident,step=j,model=m.state_dict(),optimizer=o.state_dict(),
                                cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()),f)
                f.flush();os.fsync(f.fileno())
            os.replace(t,path);print(j,'/',limit,flush=True)


@torch.inference_mode()
def score(r,loc,out):
    configure()
    q=torch.load(out/'U.pt',weights_only=True,map_location='cpu')
    assert q['step']==4992 and q['identity']['contract']==sha(P)
    if sha(loc)!=q['identity']['input_map']:raise ValueError('Use the same approved input map, including DEV paths.')
    m,_,_=new_model(settings(r,q['identity']['seed']),'cuda')
    m.load_state_dict(q['model']);m.eval()
    p=read(loc)['dev'];assert len(p)==548
    sums=torch.zeros((8,8),dtype=torch.int64);root=loc.resolve().parent
    for row,s in zip(p,r['dev'],strict=True):
        assert row['key']==s['key']
        x=native(file_at(root,row,'image',s['image_sha256']))
        gt=native(file_at(root,row,'mask',s['mask_sha256']),True)[::2,::2].copy()
        z=m(resize(x,'cuda')).argmax(1);y=torch.from_numpy(gt).to('cuda')[None].long()
        sums+=integer_confusion(z,y).cpu()
    assert int(sums.sum())==548*512**2
    result=summarize_confusion(sums.tolist())
    tag=r['reference'][q['identity']['arm']][str(q['identity']['seed'])]
    print(json.dumps(dict(protocol='DEV548',number_of_sections=548,TEST=0,model=q['identity']['arm'],
                          metrics=result,old_terminal_matches=(result['confusion']==tag['confusion']))))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('mode',choices=('check','fixture','train','score'))
    a.add_argument('--data-map',type=Path);a.add_argument('--output',type=Path)
    a.add_argument('--arm',choices=ARMS,default='V588_AB')
    a.add_argument('--seed',type=int,choices=SEEDS,default=42)
    a.add_argument('--updates',type=int,choices=(2,4992),default=4992)
    x=a.parse_args();r=contract()
    if x.mode=='check':
        torch.set_num_threads(1)
        if x.data_map:load_fit(r,x.data_map,x.arm,'cpu',True)
        print('3 x 16 schedule hashes; 14,976 updates; correct sources, D4 and slots.')
        if x.data_map:print('All 104 native labels + real caches and requested synthetic CT bytes/pixels verified.')
    elif x.mode=='fixture':fixture(r)
    elif x.data_map is None or x.output is None:a.error('Pass --data-map and --output.')
    elif x.mode=='train':train(r,x.data_map,x.output,x.arm,x.seed,x.updates)
    else:score(r,x.data_map,x.output)
