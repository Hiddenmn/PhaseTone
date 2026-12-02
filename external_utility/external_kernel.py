from __future__ import annotations
import hashlib, math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from poreaug.models import DiceCELoss,UNet

class FlatLoss(DiceCELoss):
    def forward(self, logits, target):
        ce = F.cross_entropy(logits.permute(0, 2, 3, 1).reshape(-1, self.num_classes), target.reshape(-1), weight=self.class_weights)
        p = logits.softmax(1); y = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()
        dice = (2*(p*y).sum((0, 2, 3))+1)/(p.sum((0, 2, 3))+y.sum((0, 2, 3))+1)
        weighted_dice = (dice*self.class_weights).sum()/self.class_weights.sum()
        return ce+(1.-weighted_dice)

def new_model(n, device):
    torch.manual_seed(n['seed']); torch.cuda.manual_seed_all(n['seed'])
    model = UNet(base=32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=n['lr'], weight_decay=n['weight_decay'])
    criterion = FlatLoss(torch.tensor(n['class_weights'], device=device))
    return model, optimizer, criterion

def update(n, model, optimizer, criterion, x, y, completed_updates):
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(x), y)
    if not torch.isfinite(loss):
        raise FloatingPointError('Finite ordinary U-Net loss')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), n['clip_gradient_norm'])
    if not torch.isfinite(norm):
        raise FloatingPointError('Finite complete ordinary U gradient')
    optimizer.step()
    lr = n['final_lr']+.5*(n['lr']-n['final_lr'])*(1+math.cos(math.pi*completed_updates/n['updates_each_arm']))
    optimizer.param_groups[0]['lr'] = lr
    return loss.detach()

def tree_digest(value):
    """Hash exact state values without retaining a second full CPU state."""
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(f'tensor:{tensor.dtype}:{tuple(tensor.shape)}:'.encode())
            digest.update(tensor.numpy().tobytes())
        elif isinstance(item, dict):
            digest.update(b'dict:')
            for key in sorted(item, key=lambda k: (type(k).__name__, repr(k))):
                visit(key); visit(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(f'{type(item).__name__}:{len(item)}:'.encode())
            for child in item: visit(child)
        else:
            digest.update(f'{type(item).__name__}:{repr(item)};'.encode())

    visit(value)
    return digest.hexdigest()

def canonical_pair_from_arrays(image, y8, core_id, torch, np):
    """The one CPU FP32 AA512/floor-Y8 preprocessing route, zero NN calls.

    Returns (X[1,1,512,512] float32 CPU, Y[1,512,512] uint8 CPU).
    The caller supplies already imported torch/numpy; importing this file is light.
    """
    core = int(core_id)
    shapes = ((1024,1024),(1033,1030),(1014,992))
    dtype = np.uint8 if core == 0 else np.uint16
    if core not in range(3) or image.shape != shapes[core] or image.dtype != dtype:
        raise ValueError("Declared native per-core CT dimensions/bit depth")
    if y8.shape != image.shape or y8.dtype != np.uint8 or not np.isin(y8, range(8)).all():
        raise ValueError("Same-grid canonical Y8 only; public-Y4 must never be substituted")
    divisor = np.float32(255 if core == 0 else 65535)
    x = torch.from_numpy(image.astype(np.float32) / divisor)[None, None]
    x = torch.nn.functional.interpolate(x, size=(512,512), mode="bilinear", align_corners=False, antialias=True).contiguous()
    h, w = y8.shape
    rows = np.arange(512, dtype=np.int64)*h//512
    columns = np.arange(512, dtype=np.int64)*w//512
    y = torch.from_numpy(y8[rows[:,None],columns[None,:]].copy())[None].contiguous()
    if x.dtype != torch.float32 or x.device.type != "cpu" or y.dtype != torch.uint8:
        raise RuntimeError("CPU FP32 CT and categorical Y8 preprocessing")
    return x, y

def summarize_core_confusion(matrix):
    """Report missing reference classes explicitly rather than invent an IoU."""
    if hasattr(matrix,"tolist"):matrix=matrix.tolist()
    if len(matrix)!=8 or any(len(row)!=8 or any(type(v) is not int or v<0 for v in row) for row in matrix):
        raise ValueError("Integer nonnegative8x8 confusion required")
    support=[sum(row) for row in matrix]
    predicted=[sum(matrix[i][j] for i in range(8)) for j in range(8)]
    tp=[matrix[i][i] for i in range(8)]
    unions=[support[i]+predicted[i]-tp[i] for i in range(8)]
    iou=[tp[i]/unions[i] if unions[i] else None for i in range(8)]
    dice=[2*tp[i]/(support[i]+predicted[i]) if support[i]+predicted[i] else None for i in range(8)]
    average=lambda ids:sum(iou[i] for i in ids)/len(ids) if all(support[i]>0 and iou[i] is not None for i in ids) else None
    return {"confusion":matrix,"class_support":support,"class_predicted":predicted,"class_IoU":iou,"class_Dice":dice,
            "macro8_IoU":average(range(8)),"five_oil_IoU":average(range(3,8)),"rare_oil_IoU":average((3,4,6)),
            "macro8_Dice":sum(dice)/8 if all(support) else None,"pixel_accuracy":sum(tp)/sum(support) if sum(support) else None,
            "missing_reference_classes":[i for i,v in enumerate(support) if v==0]}

def house(array, grid, fill=0):
    h,w,n=grid
    if array.ndim!=2 or array.shape!=(h,w) or max(h,w)>n or min(h,w)<=0 or n%16:
        raise ValueError('Wrong native grid or non-network housing')
    result=np.full((n,n),fill,dtype=array.dtype)
    result[:h,:w]=array
    return result

def native(array,grid):
    h,w,n=grid
    if array.shape!=(n,n) or n%16 or max(h,w)>n or min(h,w)<=0:raise ValueError('Unexpected output housing')
    return np.ascontiguousarray(array[:h,:w])

def views(y,which=range(8)):
    def one(k):
        a=np.rot90(np.flip(y,axis=1) if k>=4 else y,k%4)
        i=np.arange(512,dtype='i8')*a.shape[0]//512;j=np.arange(512,dtype='i8')*a.shape[1]//512
        return torch.from_numpy(a[np.ix_(i,j)].copy())[None]
    return tuple(one(k) for k in which)

def view_x(x,k):
    return (x.flip(-1) if k>=4 else x).rot90(k%4,(-2,-1)).contiguous()

def convert(x,y,core):
    # Multiplying an 8-bit value by 257 changes only its representation, not its normalized level.
    if x.dtype==np.uint8:x=x.astype(np.uint16)*np.uint16(257)
    return canonical_pair_from_arrays(x,y,2 if core=='Bentheimer' else 1,torch,np)

def reflect_indices(length: int, radius: int, device: torch.device) -> torch.Tensor:
    """Half-sample reflection, matching scipy.ndimage's 'reflect' convention."""
    if length < 1 or radius < 0:
        raise ValueError("invalid reflection dimensions")
    index = torch.arange(-radius, length + radius, device=device) % (2 * length)
    return torch.where(index < length, index, 2 * length - 1 - index)

class PairCoordinate(nn.Module):
    """Invertible continuous image coordinate; raw control uses B=0.5."""

    def __init__(self, means, translated: bool, sigma: float = .5):
        super().__init__()
        means = torch.as_tensor(means, dtype=torch.float32)
        if means.shape != (4, 4) or not torch.isfinite(means).all():
            raise ValueError("expected finite stage-by-material 4x4 means")
        if bool(((means < 0) | (means > 1)).any()) or sigma <= 0:
            raise ValueError("invalid reference values or blur width")
        self.register_buffer("means", means.clone())
        self.translated = bool(translated)
        self.sigma = float(sigma)
        self.radius = int(4 * sigma + .5)
        offsets = torch.arange(-self.radius, self.radius + 1, dtype=torch.float64)
        kernel = torch.exp(-.5 * (offsets / sigma).square())
        self.register_buffer("kernel", (kernel / kernel.sum()).float())

    def reference(self, labels: torch.Tensor, stages: torch.Tensor) -> torch.Tensor:
        if labels.ndim != 3 or stages.shape != (len(labels),):
            raise ValueError("expected NHW labels and N stage IDs")
        if not self.translated:
            return torch.full((len(labels), 1, *labels.shape[-2:]), .5,
                              device=labels.device, dtype=self.means.dtype)
        # Classes 3--7 are all oil: oil form is not a separate CT material.
        material = labels.long().clamp_max(3)
        values = self.means[stages.long()[:, None, None], material][:, None]
        h, w = values.shape[-2:]
        padded = values.index_select(-2, reflect_indices(h, self.radius, values.device))
        padded = padded.index_select(-1, reflect_indices(w, self.radius, values.device))
        # Separable filtering matches the SciPy oracle and avoids a 25-term
        # FP32 accumulation discrepancy on the full-resolution CT reference.
        horizontal = F.conv2d(padded, self.kernel[None, None, None, :])
        return F.conv2d(horizontal, self.kernel[None, None, :, None])

    def encode(self, image, labels, stages):
        return 2 * (image - self.reference(labels, stages))

    def decode(self, residual, labels, stages):
        return self.reference(labels, stages) + residual / 2

    def translate(self, image, previous_labels, next_labels, stages):
        """Hold texture residual fixed while translating the material reference."""
        return self.decode(self.encode(image, previous_labels, stages), next_labels, stages)

    def clip_clean(self, residual, estimated_clean_labels, stages, diagnostics=None):
        # This standard finite-image clipping is approximate, not the exact
        # unclipped Gaussian reverse posterior. Bounds follow the estimated
        # clean mask, not the noisy categorical mask at an intermediate time.
        reference = self.reference(estimated_clean_labels, stages)
        image = reference + residual / 2
        if diagnostics is not None:
            diagnostics.setdefault("clean_clip_fraction_by_step", []).append(
                float(((image < 0) | (image > 1)).float().mean()))
        return 2 * (image.clamp(0, 1) - reference)
