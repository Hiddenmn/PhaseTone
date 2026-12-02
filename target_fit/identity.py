import hashlib
import torch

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
