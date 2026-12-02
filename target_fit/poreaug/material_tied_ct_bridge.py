"""One physical-oil conditioning route; paired fine labels remain untouched.

This is a domain restriction of the existing bridge, not a new general bridge
algorithm. Keep the original width for the controlled conditioning comparison.
"""
from __future__ import annotations

import torch

from poreaug.fixed_native_ct_diffusion import FixedNativeCTUNet


class MaterialTiedCTUNet(FixedNativeCTUNet):
    def forward(self, state, fixed_phases, time, stages):
        if fixed_phases.dtype != torch.long or ((fixed_phases < 0) | (fixed_phases > 7)).any():
            raise ValueError("Expected the original eight-class integer label fields")
        return super().forward(state, fixed_phases.clamp_max(3), time, stages)
