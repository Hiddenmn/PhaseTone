"""Native CT/detail and eight-label pair diffusion with one 512-grid U-Net.

All four orthonormal Haar image bands and all four categorical subpixel fields
come from an actual native image/mask pair. A fixed fit-only band RMS controls
Gaussian noise amplitude; image decoding translates with the current material
mask. Wavelet diffusion and variance normalization are prior art. This is an
independent paired-domain prototype, not the official WaveDiff/DD-GAN model.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from poreaug.joint_pair_diffusion import JointPairProcess, as_onehot
from poreaug.material_translated_pair_diffusion import PairCoordinate, gaussian_reverse
from poreaug.models import ConditionalDiffusionUNet


def haar(image: torch.Tensor) -> torch.Tensor:
    if image.ndim != 4 or image.shape[1] != 1 or any(n % 2 for n in image.shape[-2:]):
        raise ValueError("Haar requires an N1HW field with even spatial dimensions")
    a, b = image[..., ::2, ::2], image[..., ::2, 1::2]
    c, d = image[..., 1::2, ::2], image[..., 1::2, 1::2]
    return torch.cat(((a+b+c+d)/2, (-a+b-c+d)/2,
                      (-a-b+c+d)/2, (a-b-c+d)/2), 1)


def inverse_haar(bands: torch.Tensor) -> torch.Tensor:
    if bands.ndim != 4 or bands.shape[1] != 4:
        raise ValueError("inverse Haar requires four image bands")
    ll, lh, hl, hh = bands.split(1, 1)
    pixels = torch.cat(((ll-lh-hl+hh)/2, (ll+lh-hl-hh)/2,
                        (ll-lh+hl-hh)/2, (ll+lh+hl+hh)/2), 1)
    return F.pixel_shuffle(pixels, 2)


def pack_labels(labels: torch.Tensor) -> torch.Tensor:
    if labels.ndim != 3 or any(n % 2 for n in labels.shape[-2:]):
        raise ValueError("label packing requires an NHW even field")
    return torch.stack((labels[..., ::2, ::2], labels[..., ::2, 1::2],
                        labels[..., 1::2, ::2], labels[..., 1::2, 1::2]), 1)


def unpack_labels(phases: torch.Tensor) -> torch.Tensor:
    if phases.ndim != 4 or phases.shape[1] != 4:
        raise ValueError("label unpacking requires four subpixel fields")
    return F.pixel_shuffle(phases, 2)[:, 0]


class NativeDetailPairUNet(nn.Module):
    def __init__(self, base: int = 32):
        super().__init__()
        self.network = ConditionalDiffusionUNet(36, 0, 8, base)

    def forward(self, bands, phases, time, condition):
        n, _, h, w = bands.shape
        onehot = as_onehot(phases.reshape(n*4, h, w), 8).reshape(n, 32, h, w)
        state = torch.cat((bands, 2*onehot - 1), 1)
        result = self.network(state, time, state[:, :0], condition)
        return result[:, :4].float(), result[:, 4:].reshape(n, 4, 8, h, w).float()


class NativePairCoordinate(nn.Module):
    """Fit-only material reference plus normalized, reversible image bands."""
    def __init__(self, means, scales, detail: bool):
        super().__init__()
        values = torch.as_tensor(scales, dtype=torch.float32)
        if values.shape != (4,) or not torch.isfinite(values).all() or bool((values <= 0).any()):
            raise ValueError("expected four finite positive band scales")
        if not torch.isclose(values[1], values[2], atol=1e-7, rtol=1e-6):
            raise ValueError("horizontal/vertical scales must share the D4-symmetric value")
        self.register_buffer("scales", values.reshape(1, 4, 1, 1))
        # One native pixel corresponds to the previous half-pixel 512 reference.
        self.material = PairCoordinate(means, True, sigma=1.)
        self.detail = bool(detail)

    def encode(self, image, labels, stages):
        reference = self.material.reference(labels, stages)
        state = haar(2*(image-reference)) / self.scales
        if not self.detail:
            # Low-detail ablation is a valid bounded clean distribution, not
            # a denoiser asked to predict missing independent Gaussian noise.
            state = self.clip_clean(state, pack_labels(labels), stages)
        return state

    def decode(self, state, phases, stages):
        reference = self.material.reference(unpack_labels(phases), stages)
        return reference + inverse_haar(state*self.scales)/2

    def clip_clean(self, state, estimated_phases, stages, diagnostics=None):
        reference = self.material.reference(unpack_labels(estimated_phases), stages)
        bands = state*self.scales
        if self.detail:
            image = reference + inverse_haar(bands)/2
            clipped = haar(2*(image.clamp(0, 1)-reference)) / self.scales
        else:
            # A constant residual in one 2x2 native cell is LL/2. Hence the
            # physical-image bounds are -4*min(B) <= LL <= 4*(1-max(B)).
            b = F.pixel_unshuffle(reference, 2)
            lower, upper = -4*b.amin(1, keepdim=True), 4*(1-b.amax(1, keepdim=True))
            ll = bands[:, :1]
            bounded = torch.maximum(torch.minimum(ll, upper), lower)
            projected = torch.cat((ll, torch.zeros_like(bands[:, 1:])), 1)
            image = reference + inverse_haar(projected)/2
            clipped = torch.cat((bounded, torch.zeros_like(bands[:, 1:])), 1) / self.scales
        if diagnostics is not None:
            diagnostics.setdefault("clean_clip_fraction_by_step", []).append(
                float(((image < 0) | (image > 1)).float().mean()))
        return clipped


def corrupt_pair(process: JointPairProcess, coordinate: NativePairCoordinate,
                 image, labels, stages, time, image_rng, label_rng):
    clean = coordinate.encode(image, labels, stages)
    phases = pack_labels(labels)
    a = process.coefficient(time)
    noise = torch.randn(clean.shape, device=clean.device, generator=image_rng)
    noisy = a.sqrt()*clean + (1-a).sqrt()*noise
    keep = torch.rand(phases.shape, device=phases.device, generator=label_rng) < a
    replacement = torch.randint(8, phases.shape, device=phases.device, generator=label_rng)
    return noisy, torch.where(keep, phases, replacement), noise


def phase_posterior(process: JointPairProcess, clean_probability, phases, time, previous=None):
    n, _, _, h, w = clean_probability.shape
    probability = process.posterior(clean_probability.reshape(n*4, 8, h, w),
                                    phases.reshape(n*4, h, w), time.repeat_interleave(4),
                                    None if previous is None else previous.repeat_interleave(4))
    return probability.reshape(n, 4, 8, h, w)


@torch.no_grad()
def sample_source_pair(model, process, coordinate, source_image, source_labels,
                       stages, condition, log_prior, image_rng, label_rng,
                       start=64, monitor=None, diagnostics=None):
    """Full native-pair editing; no clean source condition after corruption."""
    if not 1 <= start <= process.timesteps:
        raise ValueError("start is outside the trained schedule")
    n, device = len(source_image), source_image.device
    t = torch.full((n,), start, dtype=torch.long, device=device)
    state, phases, _ = corrupt_pair(process, coordinate, source_image, source_labels,
                                    stages, t, image_rng, label_rng)
    for step, value in enumerate(range(start, 0, -1)):
        t = torch.full((n,), value, dtype=torch.long, device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            prediction, logits = model(state, phases, t, condition)
        if not torch.isfinite(prediction).all() or not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite native denoiser output")
        # Same fixed approximate balanced-KL calibration in both arms.
        probability = (logits + log_prior[None, None, :, None, None]).softmax(2)
        posterior = phase_posterior(process, probability, phases, t)
        if value == 1:
            next_phases = posterior.argmax(2)
        else:
            p = posterior.reshape(n*4, 8, *posterior.shape[-2:])
            next_phases = process.categorical_draw(p, label_rng).reshape_as(phases)
        clean_labels = phase_posterior(process, probability, phases, t,
                                      torch.zeros_like(t)).argmax(2)
        a = process.coefficient(t)
        clean = (state-(1-a).sqrt()*prediction)/a.sqrt()
        clean = coordinate.clip_clean(clean, clean_labels, stages, diagnostics)
        state = gaussian_reverse(process, state, t, clean, image_rng)
        phases = next_phases
        if monitor is not None and (step+1) % 8 == 0:
            monitor(step+1)
    image, labels = coordinate.decode(state, phases, stages), unpack_labels(phases)
    if not torch.isfinite(image).all() or bool(((image < -2e-6) | (image > 1+2e-6)).any()):
        raise RuntimeError("invalid native clean-image decode")
    return image.clamp(0, 1), labels
