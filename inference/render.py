"""Fixed-label Pak CT inference, independent of the training workspace."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from PIL import Image


def file_hash(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pixel_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def settings():
    c = json.loads((HERE/"artifact.json").read_text("utf-8"))
    for name, digest in c["files"].items():
        p = (HERE/name).resolve()
        if HERE not in p.parents or file_hash(p) != digest:
            raise ValueError(f"Bundled implementation differs: {name}")
    return c


def test_mask():
    """Made-up indexed label, no project, scanner or measured CT data."""
    y, x = np.ogrid[:1024, :1024]
    q = np.where((x-508)**2+(y-512)**2<451**2,1,0).astype(np.uint8)
    blob = lambda yy,xx,sy,sx: ((y-yy)/sy)**2+((x-xx)/sx)**2<1.
    q[blob(480,510,31,212)] = 2
    q[blob(228,462,9,89)] = 3
    q[(y>295)&(y<342)&(x>284)&(x<342)&((y-295)*2>x-280)] = 4
    q[blob(641,294,33,38)] = 5
    q[blob(498,735,96,18)] = 6
    q[blob(698,601,75,89)|blob(658,645,56,68)] = 7
    return q


def read_mask(p):
    with Image.open(p) as im:
        if im.mode not in ("L", "P"):
            raise ValueError("Expected a single-channel or indexed label; do not use an RGB overlay.")
        x = np.array(im)
    if x.shape != (1024,1024) or x.dtype != np.uint8 or x.max() > 7:
        raise ValueError("Expected native 1024x1024 label IDs 0--7. No resizing or relabeling.")
    return x


def load_model(c, kind, p, torch):
    from poreaug.material_tied_ct_bridge import MaterialTiedCTUNet
    from poreaug.fixed_native_ct_diffusion import FixedNativeCTProcess
    from angular_kernel import AngularGaussian
    from identity import tree_digest

    model = MaterialTiedCTUNet(32)
    m = c["models"][kind]
    if kind == "v588":
        allowed = [np._core.multiarray._reconstruct,np.ndarray,np.dtype,type(np.dtype("uint32"))]
        # The archive includes an unused saved NumPy training RNG. The exact
        # original checkpoint hash was verified before this function is called.
        with torch.serialization.safe_globals(allowed):
            a = torch.load(p,map_location="cpu",weights_only=True,mmap=True)
        if a["step"] != 1024:
            raise ValueError("Not the final continuation EMA")
        model.load_state_dict(a["ema"],strict=True)
        law = FixedNativeCTProcess("label_ct_bridge",c["timesteps"])
    else:
        a = torch.load(p,map_location="cpu",weights_only=True)
        if (a["step"],a["process"],a["prediction_type"],a["digest"]) != (
            5120,"conditional_ddpm","angular_v",m["state_digest"]
        ) or tree_digest(a["weights"]) != m["state_digest"]:
            raise ValueError("Not the archived Gaussian comparator EMA")
        model.load_state_dict(a["weights"],strict=True)
        law = AngularGaussian(c["timesteps"])
    del a
    if sum(b.numel() for b in model.parameters()) != c["parameters"]:
        raise ValueError("Generator parameter count changed")
    return model.eval().requires_grad_(False).cuda(), law.cuda()


def inference(c, args, y, stage, seeds, checkpoint_sha):
    import torch
    from poreaug.fixed_native_ct_diffusion import sample_fixed_native_ct
    from poreaug.native_detail_pair_diffusion import NativePairCoordinate
    from poreaug.resumable_fixed_ct_sampling import resume_fixed_ct_sample
    import poreaug

    if Path(poreaug.__file__).resolve().parent != HERE/"poreaug":
        raise RuntimeError("Only the bundled PoreAug modules may be loaded")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The frozen generation path requires BF16-capable CUDA.")
    if torch.cuda.mem_get_info()[0] < 3*2**30:
        raise RuntimeError("At least 3 GiB CUDA memory must be free before sampling.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.fixture:
        torch.cuda.set_per_process_memory_fraction(.20)
    model, law = load_model(c,args.model,args.weights,torch)
    xy = NativePairCoordinate(c["reference_means_01"],c["band_scales"],True).cuda()
    Y = torch.from_numpy(y)[None].cuda().long()
    s = torch.tensor([c["stage_order"].index(stage)],device="cuda")
    calls = 0

    def hook(*_):
        nonlocal calls
        calls += 1

    h = model.register_forward_hook(hook)
    path = args.output
    n = c["calls_per_draw"]
    rows = []
    try:
        if path is not None:
            path.mkdir(parents=True,exist_ok=False)
        with torch.inference_mode():
            for seed in seeds:
                fn = resume_fixed_ct_sample if args.model=="v588" else sample_fixed_native_ct
                before = calls
                x,z,g = fn(model,law,xy,Y,s,torch.Generator(device="cuda").manual_seed(seed),calls=n)
                if not torch.equal(Y,z) or pixel_hash(Y[0].cpu().numpy().astype(np.uint8))!=pixel_hash(y):
                    raise RuntimeError("The fixed label changed")
                if calls-before!=n or len(g)!=n:
                    raise RuntimeError("Sample did not use the fixed call budget")
                a = np.rint(x[0,0].cpu().numpy()*255).astype(np.uint8)
                if a.shape != (1024,1024) or int(a.min()) == int(a.max()):
                    raise RuntimeError("Invalid grayscale CT result")
                r = dict(seed=seed,shape=list(a.shape),ct_pixels_sha256=pixel_hash(a),
                         clipping_sha256=pixel_hash(np.array(g,dtype="f4")),calls=calls-before,
                         min_DN=int(a.min()),max_DN=int(a.max()))
                if path is not None:
                    name = f"ct_seed{seed}.png"
                    with (path/name).open("xb") as f:Image.fromarray(a).save(f,format="PNG")
                    r.update(file=name,file_sha256=file_hash(path/name))
                rows.append(r)
    finally:
        h.remove()
    summary = dict(model=args.model,checkpoint_sha256=checkpoint_sha,stage=stage,results=rows,
        same_labels=True,label_pixels_sha256=pixel_hash(y),torch_version=str(torch.__version__),
        device=torch.cuda.get_device_name(),peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
        bundled_modules_only=True,synthetic_fixture=args.fixture,paired_CT_supplied=False)
    if path is not None:
        with (path/"draws.json").open("x",encoding="utf-8") as out:json.dump(summary,out,indent=2)
    return summary


def main():
    c = settings()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=tuple(c["models"]),required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--stage",choices=c["stage_order"])
    p.add_argument("--mask",type=Path)
    p.add_argument("--seed",type=int,nargs="+")
    p.add_argument("--output",type=Path,help="A new directory; existing contents are never overwritten.")
    p.add_argument("--check-input",action="store_true",help="Verify package and inputs without loading a model or GPU.")
    p.add_argument("--fixture",action="store_true",help="Use a built-in made-up mask with no file output.")
    a = p.parse_args()
    digest = file_hash(a.weights)
    if digest != c["models"][a.model]["sha256"]:
        p.error("Checkpoint SHA-256 differs from the selected archived model; no parameters loaded.")
    if a.fixture:
        if any(v is not None for v in (a.stage,a.mask,a.seed,a.output)):
            p.error("--fixture uses the built-in mask, stage and seed, with no files written.")
        y,stage,seeds = test_mask(),"NPI-012",[81733]
    else:
        if a.mask is None or a.stage is None:
            p.error("Supply --mask and --stage.")
        if not a.check_input and (a.output is None or a.seed is None):
            p.error("Generating CT requires --output and --seed.")
        if a.output is not None and a.output.exists():
            p.error("An existing --output directory is never overwritten.")
        y,stage,seeds = read_mask(a.mask),a.stage,a.seed or []
    if len(set(seeds)) != len(seeds) or any(not 0<=s<2**63 for s in seeds):
        p.error("Use distinct nonnegative 63-bit seeds.")
    if a.check_input:
        print(json.dumps(dict(checkpoint_sha256=digest,label_pixels_sha256=pixel_hash(y),
                              stage=stage,fixture=a.fixture,CUDA_calls=0,files_written=0)))
        return
    print(json.dumps(inference(c,a,y,stage,seeds,digest),indent=2))


if __name__ == "__main__":
    main()
