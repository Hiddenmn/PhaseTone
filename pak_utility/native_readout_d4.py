"""Exact categorical readout for native-D4 before 2x decimation.

This helper is not used by the frozen V872/V873 runs. On an even native
grid, D4 and selecting label[0::2, 0::2] do not generally commute. Four
unchanged native parities suffice to express the native-first label route.
It changes no class IDs and makes no claim that this improves learning.
"""
from __future__ import annotations

import torch

# D4 convention: horizontal reflection first for views4..7, then rot90(k).
# Entries select a source parity BEFORE the ordinary coarse-grid D4.
PARITY_BEFORE_D4 = ((0, 0), (0, 1), (1, 1), (1, 0),
                    (0, 1), (0, 0), (1, 0), (1, 1))


def label_parities(native_label):
    if (native_label.ndim < 2 or native_label.shape[-2] != native_label.shape[-1]
        or native_label.shape[-1] % 2 or native_label.dtype not in
        (torch.uint8, torch.int16, torch.int32, torch.int64)):
        raise ValueError('Square even native categorical grid required')
    return tuple(native_label[..., r::2, c::2].contiguous() for r in (0, 1) for c in (0, 1))


def native_readout_d4_label(parities, view):
    if view not in range(8) or len(parities) != 4:
        raise ValueError('Four native parities and one of eight fixed views')
    first = parities[0]
    if any(p.shape != first.shape or p.dtype != first.dtype or p.device != first.device for p in parities):
        raise ValueError('Four aligned categorical readout grids')
    row, col = PARITY_BEFORE_D4[view]
    value = parities[2*row+col]
    if view >= 4:
        value = value.flip(-1)
    return value.rot90(view % 4, (-2, -1)).contiguous()
