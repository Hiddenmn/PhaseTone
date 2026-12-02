"""Portable preparation and frozen target-domain generator fitting (no DEV or U-Net)."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HOME))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_erosion
import target_fit_kernel as kernel
from external_grid import house
from angular_kernel import AngularGaussian
from poreaug.native_detail_pair_diffusion import NativePairCoordinate, pack_labels, unpack_labels
from poreaug.fixed_native_ct_diffusion import FixedNativeCTProcess, fixed_cell_weights
from poreaug.diffusion import EMA
from poreaug.material_tied_ct_bridge import MaterialTiedCTUNet
from render import settings as base_settings


def sha(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def rd(p):return json.loads(p.read_text('utf-8'))


def config():
    p=HOME/'target_fit_recipe.json';z=rd(p)
    if sha(HOME/'artifact.json')!=z['pak_inference_manifest_sha256']:
        raise ValueError('Use the matching Pak inference source package.')
    a=base_settings()
    assert a['parameters']==z['parameters']==4938980
    for n,h in z['files'].items():
        p=(HOME/n).resolve()
        if HOME not in p.parents or sha(p)!=h:raise ValueError('Changed training code or source list: '+n)
    return z


def groups(items, expected):
    g={}
    for k,ct,y in items:
        if k in g:raise ValueError('Duplicate acquisition group: '+k)
        g[k]=(Path(ct).resolve(strict=True),Path(y).resolve(strict=True))
    if set(g)!=set(expected) or not all(p.is_dir() for v in g.values() for p in v):
        raise ValueError('Supply CT and mask directories for every group listed: '+', '.join(expected))
    return g


def load(s,paths,grid):
    dirs=paths[s['source_key'][0]]; files=[]
    for field,d in zip(('CT','Y8'),dirs,strict=True):
        n=s[field]['basename']
        p=(d/n).resolve(strict=True)
        if p.parent!=d or sha(p)!=s[field]['sha256']:raise ValueError('Archive input mismatch: '+n)
        files.append(p)
    if files[0].stem!=files[1].stem:raise ValueError('Unpaired source filenames')
    with Image.open(files[0]) as im:x=np.asarray(im).copy()
    with Image.open(files[1]) as im:y=np.asarray(im).copy()
    if x.dtype!=np.uint16 or y.dtype!=np.uint8 or x.shape!=y.shape or list(x.shape)!=grid[:2] or y.max()>7:
        raise ValueError('Exact original 16-bit CT, uint8 Y8, native shape required')
    return x,y


@torch.inference_mode()
def verify_inputs(c,paths):
    """Redo phase counts plus residual-based scales without a learned model."""
    s=rd(HOME/c['sources']);grid=c['grid'];co=NativePairCoordinate([c['means_01']]*4,[1]*4,True)
    cnt=np.zeros(8,dtype='i8');sums=np.zeros(8,dtype='i8');vals=np.zeros(4,dtype='f8');n=0
    for v in s:
        x,y=load(v,paths,grid);a=house(y,grid);y0=torch.from_numpy(a)[None].long()
        x0=torch.from_numpy(house(x,grid).astype('f4'))[None,None]/65535
        r=co.encode(x0,y0,torch.tensor([0]));ok=house(binary_erosion(y!=0,iterations=6),grid)
        use=ok[::2,::2]&ok[::2,1::2]&ok[1::2,::2]&ok[1::2,1::2]
        vals+=np.square(r.numpy()[0][:,use],dtype='f8').sum(axis=1);n+=int(use.sum())
        cnt+=np.bincount(y.ravel(),minlength=8)
        sums+=np.bincount(y.ravel(),weights=x.ravel(),minlength=8).astype('i8')
    means=(np.r_[sums[:3],sums[3:].sum()]/np.r_[cnt[:3],cnt[3:].sum()]/65535).astype('f4')
    bands=np.sqrt(vals/n);bands[1:3]=np.sqrt((vals[1]+vals[2])/(2*n))
    scales=np.clip(bands,.02,1.).astype('f4')
    assert n==c['fit_cells'] and cnt.tolist()==c['native_class_counts'] and sums.tolist()==c['native_sums']
    assert means.tolist()==c['means_01'] and np.allclose(vals,c['sum_band_squares'],rtol=1e-6,atol=1e-6)
    assert np.allclose(scales,c['scales'],rtol=1e-6,atol=1e-9)
    return dict(source_pairs=len(s),files=2*len(s),means_01=means.tolist(),fitted_scale=scales.tolist(),fit_cells=n,
                max_band_sum_rel=float(np.max(np.abs(vals-np.asarray(c['sum_band_squares']))/vals)),DEV=0,TEST=0)


def bank(c,paths):
    grid=c['grid'];h,w,_=grid;spec=rd(HOME/c['sources']);out=[]
    for v in spec:
        x,y=load(v,paths,grid)
        out.append((torch.from_numpy(house(x,grid)),torch.from_numpy(house(y,grid))))
    valid=torch.from_numpy(house(np.ones((h,w),dtype='u1'),grid))[None].cuda()
    cells={k:pack_labels(kernel.trx(valid,k)).bool().all(1,keepdim=True) for k in range(8)}
    assert all(int(t.sum())==(h//2)*(w//2) for t in cells.values())
    co=NativePairCoordinate([c['means_01']]*4,c['scales'],True).cuda()
    f=np.asarray(c['native_class_counts'],'f8');f/=f.sum();cw=1/np.sqrt(f)
    return out,cells,co,torch.from_numpy((cw/(f@cw)).astype('f4')).cuda()


def init(z,arm,start,checkpoint):
    torch.manual_seed(58442);n=MaterialTiedCTUNet(32)
    assert kernel.digest(n.state_dict())==z['scratch_digest']
    if start=='Pak':
        if checkpoint is None or sha(checkpoint)!=z['initial_files'][arm]:raise ValueError('Wrong Pak source checkpoint')
        if arm=='V588':
            allow=[np._core.multiarray._reconstruct,np.ndarray,np.dtype,type(np.dtype('uint32'))]
            with torch.serialization.safe_globals(allow):w=kernel.loadstate(checkpoint)
            n.load_state_dict(w['ema'],strict=True)
        else:n.load_state_dict(kernel.loadstate(checkpoint)['weights'],strict=True)
    elif checkpoint is not None:raise ValueError('Scratch does not read a source checkpoint.')
    return n,kernel.digest(n.state_dict())


def store(p,x):
    if p.exists():
        if rd(p)!=x:raise ValueError('Existing fit reference differs: '+p.name)
        return
    temp=p.with_suffix(p.suffix+'.partial')
    with temp.open('x',encoding='utf8') as f:
        json.dump(x,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    temp.rename(p)


def train(z,core,arm,start,paths,output,source_weights):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise ValueError('Archived training uses BF16 CUDA.')
    c=z['cores'][core];out=output.resolve();reg=c['arms'][arm][start]
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    sig={'local_recipe':sha(HOME/'target_fit_recipe.json')};kernel.HERE=out
    kernel.manifest=lambda core:HOME/c['sources']
    kernel.keep=store
    def starting(*_):
        n,d=init(z,arm,start,source_weights);assert d==reg['init_digest'];return n,d
    kernel.netinit=starting
    # One invocation writes only in the explicit output tree. Do not run two jobs into it concurrently.
    output.mkdir(parents=True,exist_ok=True)
    kernel.room(True)
    b=bank(c,paths)
    kernel.run(core,arm,start,2,b,None,{'events':{core:c['events']}},sig)
    p=out/core/arm/start
    prefix=rd(p/'FIRST2.json');cols=('event','source','native_CT_sha','label_sha','noise_sha','valid_cells')
    agree=all(all(a[k]==b[k] for k in cols) for a,b in zip(prefix['early'],reg['first_two'],strict=True))
    if not agree:raise ValueError('First two archive inputs differ. No additional updates were run.')
    kernel.run(core,arm,start,832,b,None,{'events':{core:c['events']}},sig)
    receipt=rd(p/'TRAIN.json');assert receipt['steps']==832 and sha(p/'ema.pt')==receipt['weight_sha']
    return dict(steps=832,first_two_inputs_identical=agree,ema_tensors_equal_archive=receipt['final_ema_digest']==reg['final_tensor_digest'],
                fit_only=True,DEV=0,TEST=0)


def fixture(z):
    """Synthetic 64x64 data only; exercises inverse, gradient, AdamW and EMA for both laws."""
    co=NativePairCoordinate([[0.04,.35,.24,.44]]*4,[.055,.02,.02,.02],True)
    rng=torch.Generator().manual_seed(178)
    y=torch.randint(8,(1,64,64),generator=rng); x=torch.rand((1,1,64,64),generator=rng)
    stage=torch.tensor([2]);tt=torch.tensor([39]);ph=pack_labels(y);assert torch.equal(unpack_labels(ph),y)
    r=co.encode(x,y,stage);assert (co.decode(r,ph,stage)-x).abs().max().item()<2e-7
    eps=torch.randn(r.shape,generator=rng);out={}
    n,d=init(z,'V588','scratch',None);assert d==z['scratch_digest']
    for arm,law in {'V588':FixedNativeCTProcess('label_ct_bridge',128),'Gaussian_v':AngularGaussian(128)}.items():
        net,old=init(z,arm,'scratch',None);opt=torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=1e-4);ema=EMA(net,.995)
        noisy,target=law.corrupt(r,tt,eps);error=float((law.predict_clean(noisy,target,tt)-r).abs().max())
        assert error<1e-4
        g=net(noisy,ph,tt,stage);w=fixed_cell_weights(ph,torch.ones(8));loss=(w*(g-target).square().mean(1,keepdim=True)).sum()/w.sum()
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.);assert torch.isfinite(loss) and torch.isfinite(norm)
        opt.step();ema.update(net);assert kernel.digest(ema.state_dict())!=old
        out[arm]=dict(exact_target_residual_error=error,loss=float(loss.detach()),synthetic_updates=1)
    return dict(fixture_64=True,check=out,real_CT=0,DEV=0,TEST=0)


def cli():
    ap=ArgumentParser();ap.add_argument('mode',choices=('self-test','verify-inputs','train'))
    ap.add_argument('--core',choices=('Bentheimer','WF1'));ap.add_argument('--arm',choices=('V588','Gaussian_v'))
    ap.add_argument('--initial',choices=('Pak','scratch'));ap.add_argument('--group',nargs=3,action='append',default=[])
    ap.add_argument('--output',type=Path);ap.add_argument('--source-weights',type=Path);a=ap.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1);z=config()
    if a.mode=='self-test':
        if a.core or a.group or a.output or a.source_weights:ap.error('No study inputs for self-test.')
        info=fixture(z)
    else:
        if a.core is None:ap.error('Select the exact core and its groups.')
        c=z['cores'][a.core];g=groups(a.group,c['groups'])
        if a.mode=='verify-inputs':info=verify_inputs(c,g)
        else:
            if not (a.arm and a.initial and a.output):ap.error('Training requires arm, initialization and output directory.')
            info=train(z,a.core,a.arm,a.initial,g,a.output,a.source_weights)
    print(json.dumps(info,indent=2))


if __name__=='__main__':cli()
