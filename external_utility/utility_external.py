"""Independent replay of the two local 104+208 external-core U-Net protocols."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from external_kernel import (new_model, update, tree_digest, convert, views, view_x,
                             PairCoordinate, house, native, summarize_core_confusion)

HOME = Path(__file__).resolve().parent
PLAN = HOME / "EXTERNAL_U_4992.json"
CORES = ("Bentheimer", "WF1")
ARMS = ("V588", "Gaussian_v", "elastic", "replay_D4", "replay_noD4", "bootstrap_D4", "material_mean")
FILE_ARMS = ARMS[:3]
SEEDS = (42, 123, 456)


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def pix(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def read(path):
    return json.loads(path.read_text("utf-8"))


def cfg(p, seed):
    return dict(seed=seed, **p["optimizer_and_loss"])


def check_contract():
    r = read(PLAN)
    assert r["protocol"] == "core-local_104_fit_208_aux_4992" and r["TEST"] == 0
    assert set(r["cores"]) == set(CORES) and r["arms"] == list(ARMS)
    for name, h in r["members"].items():
        file = (HOME / name).resolve()
        assert HOME in file.parents and sha(file) == h
    groups = r["schedules"]
    for s in map(str, SEEDS):
        rows, boot = (groups[k][s] for k in ("common", "bootstrap_D4"))
        assert len(rows) == len(boot) == 16
        exp = Counter((i, d) for i in range(104) for d in (None, 0, 1))
        for x, y in zip(rows, boot, strict=True):
            assert len(x) == len(y) == 312
            assert [a["view"] for a in x] == [a["view"] for a in y]
            assert Counter((a["fit_index"], a["draw"]) for a in x) == exp
            assert Counter(a["draw"] for a in y) == {None: 104, 0: 104, 1: 104}
            for a in (*x, *y):
                assert 0 <= a["fit_index"] < 104 and 0 <= a["view"] < 8
                assert (a["kind"] == "fit" and a["draw"] is None) or (a["kind"] == "bank" and a["draw"] in (0, 1))
        for name in groups:
            assert list(map(tree_digest, groups[name][s])) == r["schedule_hashes"][name][s]
    for c, p in r["cores"].items():
        n, far = (90, 72) if c == "Bentheimer" else (300, 263)
        assert len(p["fit"]) == 104 and len({tuple(q["key"]) for q in p["fit"]}) == 104
        assert len(p["dev"]) == n and sum(q["distance"] > 20 for q in p["dev"]) == far
        assert not {tuple(q["key"]) for q in p["fit"]}.intersection(tuple(q["key"]) for q in p["dev"])
        assert sum(p["class_counts_native"]) == 104 * p["grid"][0] * p["grid"][1]
        assert p["logits"] == ("native_then_argmax" if c == "Bentheimer" else "512_argmax")
    return r


def file_at(folder, row, path, expected):
    p = Path(path)
    if p.is_absolute():
        raise ValueError("Use paths relative to the supplied data-map file.")
    q = (folder / p).resolve(strict=True)
    if sha(q) != expected:
        raise ValueError(f'{row["key"]}: file does not match its frozen CT, label or augmentation draw')
    return q


def pair(folder, row, where, grid):
    xs = []
    for k, dtype in (("image", np.uint16), ("mask", np.uint8)):
        p = file_at(folder, row, where[k], row[k+"_sha256"])
        with Image.open(p) as im:
            a = np.array(im)
        if a.shape != tuple(grid[:2]) or a.dtype != dtype:
            raise ValueError(f"{k} dimensions or bit depth differs")
        xs.append(a)
    if xs[1].max() >= 8:
        raise ValueError("Eight-class integer labels required")
    return tuple(xs)


def axis_reference(y, p, coord):
    # This is the untrained material-only comparator, not V588 with a measured input at inference.
    yy = torch.from_numpy(house(y, p["grid"]))[None].long()
    x = coord.reference(yy, torch.tensor([0]))[0, 0].numpy()
    return np.rint(255 * native(x, p["grid"])).astype("u1")


def read_bank(folder, row, loc, ar, d, y):
    spec = row["banks"][ar][d]
    p = file_at(folder, row, loc[ar][d], spec["file_sha"])
    if ar == "elastic":
        with np.load(p, allow_pickle=False) as z:
            a, w = z["x"], z["y"]
        assert a.dtype == np.float32 and a.shape == (512, 512) and np.isfinite(a).all()
        assert w.dtype == np.uint8 and w.shape == y.shape and w.max() < 8 and pix(w) == spec["y"]
        assert pix(a) == spec["x"]
        return torch.from_numpy(a)[None, None], views(w)
    with Image.open(p) as im:
        assert im.mode == "L"
        a = np.array(im)
        metadata = json.loads(im.info["locked_pair"])
    if a.dtype != np.uint8 or a.shape != y.shape or pix(a) != spec["x"] or pix(y) != spec["y"]:
        raise ValueError("Wrong native draw or eight-class label")
    assert all(metadata[k] == v for k, v in spec["identity"].items())
    return a


def load(p, location, core, arms, device="cpu", keep_bank=False):
    d = read(location)["cores"][core]["fit"]
    before = np.zeros(8, dtype=np.int64)
    real = []
    bank = {a: [[], []] for a in arms}
    counts = Counter()
    assert len(d) == 104
    mat = PairCoordinate([p["means_01"]]*4, True, sigma=1.)
    for i, (r, paths) in enumerate(zip(p["fit"], d, strict=True)):
        assert r["key"] == paths["key"] and r["i"] == i
        x, y = pair(location.resolve().parent, r, paths, p["grid"])
        assert pix(y) == r["y"]
        counts["TRAIN_image_label_files"] += 2
        before += np.bincount(y.ravel(), minlength=8)
        cx, cy = convert(x, y, core)
        v = views(y)
        assert torch.equal(cy, v[0])
        if keep_bank:
            ys = tuple(u.to(device) for u in v)
            acc = cx.to(device), ys
            real.append(acc)
        for a in arms:
            if a in FILE_ARMS:
                for j in (0, 1):
                    zz = read_bank(location.resolve().parent, r, paths, a, j, y)
                    counts[a+"_files"] += 1
                    if keep_bank:
                        if a == "elastic":
                            image, labs = zz
                            val = image.to(device), tuple(q.to(device) for q in labs)
                        else:
                            im, gt = convert(zz, y, core)
                            assert torch.equal(gt, cy)
                            val = im.to(device), ys
                        bank[a][j].append(val)
            else:
                if a == "material_mean":
                    mx = axis_reference(y, p, mat)
                    if i in (0, 103):
                        assert pix(mx) == p["material_anchor_px"][str(i)]
                        counts["material_anchor"] += 1
                    if keep_bank:
                        m, t = convert(mx, y, core)
                        assert torch.equal(t, cy)
                        v0 = m.to(device), ys
                elif keep_bank:
                    v0 = acc
                if keep_bank:
                    for j in (0, 1):
                        bank[a][j].append(v0)
    assert before.tolist() == p["class_counts_native"]
    if keep_bank:
        assert len(real) == 104 and all(len(b)==104 for a in bank.values() for b in a)
    return real, bank, dict(counts)


def fixture(r):
    torch.set_num_threads(1)
    for c, p in r["cores"].items():
        for seed in SEEDS:
            n = cfg(p, seed)
            m, o, fn = new_model(n, "cpu")
            assert tree_digest(m.state_dict()) == p["initial"][str(seed)]
            assert tree_digest(o.state_dict()) == p["empty"][str(seed)]
        h, w = p["grid"][:2]
        y = ((np.arange(h)[:,None] + np.arange(w)[None,:]*3) % 8).astype("u1")
        g = ((np.arange(h)[:,None]*803 + np.arange(w)[None,:]*211) % 65536).astype("u2")
        x, v = convert(g, y, c)
        for k, q in enumerate(views(y)):
            a = y[:, ::-1] if k >= 4 else y
            a = np.rot90(a, k % 4)
            # Independent integer floor coordinate check on a non-square grid.
            u, v0 = (np.linspace(0, n0, num=512, endpoint=False).astype("i8") for n0 in a.shape)
            assert torch.equal(q[0], torch.from_numpy(a[u[:,None],v0[None,:]].copy()))
        x0, y0 = view_x(x,3)[..., :64,:64], views(y)[3][...,:64,:64].long()
        loss = update(n, m, o, fn, x0, y0, 1)
        assert torch.isfinite(loss) and all(int(z["step"]) == 1 for z in o.state.values())
        print(c, "three archived initial/state digests, eight non-square D4 views, one CPU toy step.", flush=True)
    known = [[int(i == j) for j in range(8)] for i in range(8)]
    assert summarize_core_confusion(known)["five_oil_IoU"] == 1.


def runtime():
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 4 * 2**30:
        raise RuntimeError("CUDA with 4 GiB free required; run one model at a time.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train(r, c, arm, seed, location, out, limit):
    runtime()
    p = r["cores"][c];n=cfg(p, seed)
    out=out.resolve()
    if HOME not in out.parents:
        raise ValueError("Make the output folder inside the extracted benchmark.")
    out.mkdir(parents=True, exist_ok=True)
    model,opt,loss=new_model(n,"cuda")
    sid=str(seed)
    assert tree_digest(model.state_dict())==p["initial"][sid] and tree_digest(opt.state_dict())==p["empty"][sid]
    identity=dict(plan=sha(PLAN),sources=sha(location),core=c,arm=arm,seed=seed)
    path=out/"U.pt";draft=out/"U.partial"
    pos=0
    if path.exists():
        z=torch.load(path,weights_only=True,map_location="cpu")
        assert z["identity"] == identity
        pos=int(z["updates"])
        if pos>=limit:
            raise ValueError("This fixed run already reached that checkpoint.")
        model.load_state_dict(z["model"]);opt.load_state_dict(z["optimizer"])
        torch.set_rng_state(z["cpu"]);torch.cuda.set_rng_state(z["cuda"]);del z
        assert all(int(a["step"])==pos for a in opt.state.values())
    real,banks,_=load(p,location,c,(arm,),device="cuda",keep_bank=True)
    xys=banks[arm]
    mode="bootstrap_D4" if arm=="bootstrap_D4" else "common"
    events=[x for ep in r["schedules"][mode][sid] for x in ep]
    model.train()
    for j in range(pos,limit):
        e=events[j]; i=e["fit_index"]; k=0 if arm=="replay_noD4" else e["view"]
        x,y=real[i] if e["kind"]=="fit" else xys[e["draw"]][i]
        update(n,model,opt,loss,view_x(x,k),y[k].long(),j+1)
        if j+1 in (2,limit) or (j+1)%156==0:
            with draft.open("xb") as f:
                torch.save(dict(identity=identity,updates=j+1,model=model.state_dict(),optimizer=opt.state_dict(),
                                cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()),f)
                f.flush();os.fsync(f.fileno())
            os.replace(draft,path)
            print(c,arm,seed,j+1,"/4992",flush=True)


@torch.inference_mode()
def score(r, location, out):
    runtime()
    checkpoint=torch.load(out/"U.pt",weights_only=True,map_location="cpu")
    meta=checkpoint["identity"];assert checkpoint["updates"]==4992 and meta["plan"]==sha(PLAN)
    if meta["sources"]!=sha(location):
        raise ValueError("Use the same data-map as the training run.")
    c=meta["core"];p=r["cores"][c];model,_,_=new_model(cfg(p,meta["seed"]),"cuda")
    model.load_state_dict(checkpoint["model"]);model.eval()
    del checkpoint
    paths=read(location)["cores"][c]["dev"];all0=np.zeros((8,8),dtype=np.int64);far=all0.copy()
    for i,(row,loc) in enumerate(zip(p["dev"],paths,strict=True)):
        assert row["key"]==loc["key"]
        x,y=pair(location.resolve().parent,row,loc,p["grid"])
        a,b=convert(x,y,c)
        logits=model(a.cuda())
        if c=="Bentheimer":
            logits=F.interpolate(logits,size=y.shape,mode="bilinear",align_corners=False)
            gt=y
        else:
            gt=b[0].numpy()
        pr=logits.argmax(1)[0].cpu().numpy().astype("u1")
        cm=np.bincount((8*gt+pr).ravel(),minlength=64).reshape(8,8)
        assert cm.sum(1).tolist()==row["marginals"]
        all0+=cm
        if row["distance"]>20:far+=cm
    vals={k:summarize_core_confusion(m.tolist()) for k,m in (("all",all0),("far20",far))}
    refs=p["reference"][meta["arm"]][str(meta["seed"])]
    same={k:vals[k]["confusion"]==refs[k]["confusion"] for k in vals}
    print(json.dumps(dict(core=c,arm=meta["arm"],seed=meta["seed"],scope="registered_local_DEV_only",
                          metrics=vals,archived_integer_match=same,TEST=0),allow_nan=False))


def main():
    cmd=ArgumentParser(description=__doc__)
    cmd.add_argument("mode",choices=("check","fixture","train","score"))
    cmd.add_argument("--core",choices=CORES)
    cmd.add_argument("--arm",choices=(*ARMS,"all"),default="all")
    cmd.add_argument("--seed",type=int,choices=SEEDS,default=42)
    cmd.add_argument("--updates",type=int,choices=(2,4992),default=4992)
    cmd.add_argument("--data-map",type=Path)
    cmd.add_argument("--output",type=Path)
    a=cmd.parse_args();r=check_contract()
    if a.mode=="fixture":
        fixture(r)
    elif a.mode=="check":
        torch.set_num_threads(1)
        if a.data_map:
            for c in (CORES if a.core is None else (a.core,)):
                _,_,cnt=load(r["cores"][c],a.data_map,c,ARMS if a.arm=="all" else (a.arm,))
                print(c,json.dumps(cnt,sort_keys=True),flush=True)
        print("Two fixed schedule families; 96 epoch digests; no training or validation CT reads.")
    elif a.data_map is None or a.output is None:
        cmd.error("Supply --data-map and --output.")
    elif a.mode=="score":
        score(r,a.data_map,a.output)
    elif a.core is None or a.arm=="all":
        cmd.error("Select one --core and one --arm for training.")
    else:
        train(r,a.core,a.arm,a.seed,a.data_map,a.output,a.updates)


if __name__=="__main__":
    main()
