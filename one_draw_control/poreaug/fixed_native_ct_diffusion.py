"""Whole-native-CT synthesis with immutable eight-class label conditions.

One backbone sees reversible1024-detail coordinates on a512 grid. The two
processes are established conditional DDPM and constant-diffusivity I2SB-like
bridge, implemented independently. In material-reference residual coordinates
the bridge's image endpoint is zero, not an observed clean CT. No categorical
process, teacher, secondary branch, morphology classifier or relabeling.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from poreaug.diffusion import cosine_beta_schedule
from poreaug.models import ConditionalDiffusionUNet
from poreaug.native_detail_pair_diffusion import pack_labels

ARMS = ("conditional_ddpm", "label_ct_bridge")


class FixedNativeCTUNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.network = ConditionalDiffusionUNet(4, 32, 4, base)

    def forward(self, state, fixed_phases, time, stages):
        if state.ndim != 4 or state.shape[1] != 4 or fixed_phases.shape != state.shape:
            raise ValueError("Expected four native bands and four label subpixel fields")
        if ((fixed_phases < 0) | (fixed_phases > 7)).any():
            raise ValueError("Known eight-class labels are invalid")
        n, _, h, w = fixed_phases.shape
        condition = F.one_hot(fixed_phases.long(), 8).permute(0, 1, 4, 2, 3).reshape(n, 32, h, w)
        global_condition = F.one_hot(stages.long(), 4).float()
        return self.network(state, time, 2*condition.float()-1, global_condition).float()


def fixed_cell_weights(phases, class_weights):
    if phases.ndim != 4 or phases.shape[1] != 4 or class_weights.shape != (8,):
        raise ValueError("Expected four label fields and eight fit-only class weights")
    if ((phases < 0) | (phases > 7)).any() or not torch.isfinite(class_weights).all() or (class_weights <= 0).any():
        raise ValueError("Invalid labels or weights")
    return class_weights[phases.long()].mean(1, keepdim=True)


def weighted_noise_loss(prediction, target, phases, class_weights):
    if prediction.shape != target.shape or prediction.shape != phases.shape:
        raise ValueError("Noise and native label fields differ in shape")
    weight = fixed_cell_weights(phases, class_weights)
    return (weight*(prediction-target).square().mean(1, keepdim=True)).sum()/weight.sum()


class FixedNativeCTProcess(nn.Module):
    def __init__(self, arm, timesteps=128):
        super().__init__()
        if arm not in ARMS or timesteps < 2:
            raise ValueError("Invalid fixed-label process")
        self.arm, self.timesteps = arm, int(timesteps)
        self.register_buffer("alpha_bar", torch.cat((torch.ones(1), (1-cosine_beta_schedule(timesteps)).cumprod(0))))

    def _time(self, time, allow_zero=False):
        if time.ndim != 1 or time.dtype != torch.long:
            raise ValueError("Time must be a batch of integer indices")
        minimum = 0 if allow_zero else 1
        if ((time < minimum) | (time > self.timesteps)).any():
            raise ValueError("Time outside the fixed process")

    def coefficient(self, time):
        return self.alpha_bar[time].reshape(-1, 1, 1, 1)

    def corrupt(self, clean, time, noise):
        self._time(time)
        if clean.shape != noise.shape or len(clean) != len(time):
            raise ValueError("Noise, clean state and time must match")
        if self.arm == "conditional_ddpm":
            a = self.coefficient(time)
            return a.sqrt()*clean+(1-a).sqrt()*noise, noise
        u = (time.float()/self.timesteps).reshape(-1, 1, 1, 1)
        state = (1-u)*clean+(u*(1-u)).sqrt()*noise
        # Algebraically (state-clean)/sqrt(u), without near-clean cancellation.
        return state, -u.sqrt()*clean+(1-u).sqrt()*noise

    def predict_clean(self, state, prediction, time):
        self._time(time)
        if state.shape != prediction.shape or len(state) != len(time):
            raise ValueError("Prediction, state and time must match")
        if self.arm == "conditional_ddpm":
            a = self.coefficient(time)
            return (state-(1-a).sqrt()*prediction)/a.sqrt()
        u = (time.float()/self.timesteps).reshape(-1, 1, 1, 1)
        return state-u.sqrt()*prediction

    def reverse(self, state, clean, time, previous, noise):
        self._time(time)
        self._time(previous, allow_zero=True)
        if time.shape != previous.shape or (previous >= time).any():
            raise ValueError("Reverse time must decrease")
        if state.shape != clean.shape or state.shape != noise.shape or len(state) != len(time):
            raise ValueError("Reverse tensors differ in shape")
        if self.arm == "conditional_ddpm":
            a, ap = self.coefficient(time), self.coefficient(previous)
            ratio = a/ap
            mean = ap.sqrt()*(1-ratio)/(1-a)*clean+ratio.sqrt()*(1-ap)/(1-a)*state
            variance = (1-ratio)*(1-ap)/(1-a)
        else:
            u = (time.float()/self.timesteps).reshape(-1, 1, 1, 1)
            v = (previous.float()/self.timesteps).reshape(-1, 1, 1, 1)
            mean, variance = v/u*state+(1-v/u)*clean, v*(u-v)/u
        result = mean+variance.clamp_min(0).sqrt()*noise
        return torch.where((previous == 0)[:, None, None, None], clean, result)

    def schedule(self, calls=64):
        if not 1 <= calls <= self.timesteps:
            raise ValueError("Invalid network-call count")
        nodes = np.linspace(self.timesteps, 0, calls+1).round().astype(np.int64)
        if len(np.unique(nodes)) != calls+1 or not np.all(np.diff(nodes) < 0):
            raise RuntimeError("Sampling nodes are not strictly decreasing")
        return nodes.tolist()


@torch.inference_mode()
def sample_fixed_native_ct(model, process, coordinate, labels, stages, generator,
                           calls=64, monitor=None):
    """No measured CT input: generate a whole image from known mask and noise."""
    fixed = labels.clone()
    phases = pack_labels(fixed)
    # Consume an identical initial stream in both arms; bridge starts at B(y).
    initial_noise = torch.randn(phases.shape, device=labels.device, generator=generator)
    state = initial_noise if process.arm == "conditional_ddpm" else torch.zeros_like(initial_noise)
    clips, schedule = {}, process.schedule(calls)
    for i, (current, previous) in enumerate(zip(schedule[:-1], schedule[1:])):
        t = torch.full((len(labels),), current, dtype=torch.long, device=labels.device)
        s = torch.full_like(t, previous)
        with torch.autocast(labels.device.type, dtype=torch.bfloat16, enabled=labels.device.type == "cuda"):
            prediction = model(state, phases, t, stages)
        if not torch.isfinite(prediction).all():
            raise FloatingPointError("Nonfinite CT noise prediction")
        clean = coordinate.clip_clean(process.predict_clean(state, prediction, t), phases, stages, clips)
        noise = torch.randn(state.shape, device=state.device, generator=generator)
        state = process.reverse(state, clean, t, s, noise)
        if monitor is not None and (i+1) % 8 == 0:
            monitor(i+1)
    image = coordinate.decode(state, phases, stages)
    if not torch.equal(fixed, labels) or not torch.isfinite(image).all():
        raise RuntimeError("Known labels changed or CT is nonfinite")
    if ((image < -2e-6) | (image > 1+2e-6)).any():
        raise RuntimeError("Terminal CT outside physical image bounds")
    return image.clamp(0, 1), fixed, clips["clean_clip_fraction_by_step"]
