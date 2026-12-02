"""Material-centred Gaussian/categorical pair diffusion, one denoising network.

The continuous coordinate is r=2*(I-B(y,s)), with a fit-only four-material
reference B. Its push-forward image transition is
    I_t = B(y_t,s) + sqrt(alpha_t)*(I_(t-1)-B(y_(t-1),s)) + sqrt(beta_t)*eps/2.
Thus a material-label transition translates the image distribution in the same
step, rather than painting a fixed mask after image generation. Fine oil types
share one physical attenuation reference. This is an exploratory domain
adaptation of known residual and joint diffusion ideas, not a claim of a new
general diffusion family. It does not impose connectivity or correct oil types.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from poreaug.joint_pair_diffusion import JointPairProcess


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


def corrupt_pair(process: JointPairProcess, coordinate: PairCoordinate, image,
                 labels, stages, time, image_rng, label_rng):
    """Independent latent streams, coupled physical image/label state."""
    clean = coordinate.encode(image, labels, stages)
    a = process.coefficient(time)
    noise = torch.randn(clean.shape, device=clean.device, generator=image_rng)
    residual = a.sqrt() * clean + (1 - a).sqrt() * noise
    keep = torch.rand(labels.shape, device=labels.device, generator=label_rng) < a[:, 0]
    replacement = torch.randint(process.classes, labels.shape, device=labels.device,
                                generator=label_rng)
    return residual, torch.where(keep, labels, replacement), noise


def physical_forward_mean(process: JointPairProcess, coordinate: PairCoordinate,
                          image, previous_labels, next_labels, stages, time):
    """One-step image conditional mean, not the whole clean-to-time marginal."""
    alpha = process.coefficient(time) / process.coefficient(time - 1)
    return (coordinate.reference(next_labels, stages) + alpha.sqrt() *
            (image - coordinate.reference(previous_labels, stages)))


def gaussian_reverse(process: JointPairProcess, residual, time,
                     clean_residual, image_rng):
    a, ap = process.coefficient(time), process.coefficient(time - 1)
    alpha = a / ap
    beta = 1 - alpha
    mean = (ap.sqrt() * beta / (1 - a) * clean_residual +
            alpha.sqrt() * (1 - ap) / (1 - a) * residual)
    variance = beta * (1 - ap) / (1 - a)
    noise = torch.randn(residual.shape, device=residual.device, generator=image_rng)
    return torch.where((time > 1)[:, None, None, None],
                       mean + variance.sqrt() * noise, clean_residual)


@torch.no_grad()
def sample_source_pair(model, process: JointPairProcess, coordinate: PairCoordinate,
                       source_image, source_labels, stages, condition, log_prior,
                       image_rng, label_rng, start=64, monitor=None, diagnostics=None):
    """Joint source editing: both fields update at all start reverse steps.

    Fixed log-fit-pixel-prior calibration and terminal categorical MAP are used
    in both experiment arms. The prior correction approximates the effect of
    balanced KL training; it is not an exact Bayes correction. A source label is
    never reintroduced after initial corruption. Source CT is not restored.
    """
    if not 1 <= start <= process.timesteps:
        raise ValueError("start must be inside the trained schedule")
    n, device = len(source_image), source_image.device
    initial_time = torch.full((n,), start, dtype=torch.long, device=device)
    residual, labels, _ = corrupt_pair(process, coordinate, source_image,
                                      source_labels, stages, initial_time,
                                      image_rng, label_rng)
    for step, t_value in enumerate(range(start, 0, -1)):
        time = torch.full((n,), t_value, dtype=torch.long, device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            prediction, logits = model(residual, labels, time, condition)
        clean_probability = (logits + log_prior[None, :, None, None]).softmax(1)
        posterior = process.posterior(clean_probability, labels, time)
        next_labels = (posterior.argmax(1) if t_value == 1 else
                       process.categorical_draw(posterior, label_rng))
        clean_label_posterior = process.posterior(clean_probability, labels, time,
                                                  torch.zeros_like(time))
        estimated_clean_labels = clean_label_posterior.argmax(1)
        a = process.coefficient(time)
        clean = (residual - (1 - a).sqrt() * prediction) / a.sqrt()
        clean = coordinate.clip_clean(clean, estimated_clean_labels, stages, diagnostics)
        residual = gaussian_reverse(process, residual, time, clean, image_rng)
        labels = next_labels
        if monitor is not None and (step + 1) % 8 == 0:
            monitor(step + 1)
    image = coordinate.decode(residual, labels, stages)
    if not torch.isfinite(image).all() or not torch.isfinite(residual).all():
        raise FloatingPointError("nonfinite paired sample")
    if bool(((image < -2e-6) | (image > 1 + 2e-6)).any()):
        raise RuntimeError("terminal mask and physical clean-image clipping disagree")
    return image.clamp(0, 1), labels
