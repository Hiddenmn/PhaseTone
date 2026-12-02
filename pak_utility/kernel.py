import hashlib, math

import torch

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

def quantized(image):
    if image.ndim!=4 or image.shape[1]!=1 or not bool(torch.isfinite(image).all()):
        raise ValueError('A finite full native CT image')
    return (image.clamp(0,1)*255).round()/255

def paired_d4(image, label, view: int):
    if view not in range(8) or image.shape[-2:] != label.shape[-2:]:
        raise ValueError('One square image/label view')
    if image.shape[-1] != image.shape[-2]:
        raise ValueError('Whole square slices')
    x, y = image, label
    if view >= 4:
        x, y = x.flip(-1), y.flip(-1)
    return x.rot90(view % 4, (-2, -1)).contiguous(), y.rot90(view % 4, (-2, -1)).contiguous()

def integer_confusion(prediction, label):
    if prediction.shape != label.shape or prediction.dtype != torch.long or label.dtype != torch.long:
        raise ValueError('Same whole-grid integer prediction and GT')
    if not bool(((prediction >= 0) & (prediction < 8) & (label >= 0) & (label < 8)).all()):
        raise ValueError('Keep original eight labels')
    return torch.bincount((8 * label + prediction).flatten(), minlength=64).reshape(8, 8)

def summarize_confusion(matrix):
    """Pooled pixel confusion; all eight classes must be present."""
    if len(matrix) != 8 or any(len(row) != 8 for row in matrix):
        raise ValueError('Eight classes')
    if any(not isinstance(v, int) or v < 0 for row in matrix for v in row):
        raise ValueError('Nonnegative integer counts')
    support = [sum(row) for row in matrix]
    if any(v == 0 for v in support):
        raise ValueError('No silent absent-class substitution')
    predicted = [sum(matrix[i][j] for i in range(8)) for j in range(8)]
    intersection = [matrix[i][i] for i in range(8)]
    union = [support[i] + predicted[i] - intersection[i] for i in range(8)]
    iou = [intersection[i] / union[i] for i in range(8)]
    dice = [2 * intersection[i] / (support[i] + predicted[i]) for i in range(8)]
    return {'confusion': matrix, 'class_support': support, 'class_predicted': predicted,
            'class_IoU': iou, 'class_Dice': dice, 'macro8_IoU': sum(iou) / 8,
            'five_oil_IoU': sum(iou[3:]) / 5, 'rare_oil_IoU': sum(iou[i] for i in (3, 4, 6)) / 3,
            'macro8_Dice': sum(dice) / 8, 'pixel_accuracy': sum(intersection) / sum(support)}
