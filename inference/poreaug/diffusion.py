from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import nn


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return betas.clamp(1e-5, 0.999).float()


def extract(values: torch.Tensor, t: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    out = values.gather(0, t)
    return out.reshape(t.shape[0], *((1,) * (len(shape) - 1)))


def _validate_support(support: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Validate a binary support tensor and return it as a Boolean mask.

    Support is deliberately required to have the exact target shape.  Silent
    broadcasting can otherwise apply one sample's pore geometry to another
    sample or one channel to an unintended target channel.
    """

    if not isinstance(support, torch.Tensor):
        raise TypeError(f"support must be a torch.Tensor, got {type(support).__name__}")
    if tuple(support.shape) != tuple(reference.shape):
        raise ValueError(
            f"support shape {tuple(support.shape)} does not match reference shape {tuple(reference.shape)}"
        )
    if support.device != reference.device:
        raise ValueError(
            f"support device {support.device} does not match reference device {reference.device}"
        )
    if support.is_complex():
        raise ValueError("support must be real-valued")
    if support.dtype.is_floating_point and not torch.isfinite(support).all():
        raise ValueError("support contains non-finite values")
    binary = (support == 0) | (support == 1)
    if not bool(binary.all()):
        raise ValueError("support must contain only binary values 0 or 1")
    mask = support.bool()
    if reference.ndim == 0:
        if not bool(mask):
            raise ValueError("support must not be empty")
    else:
        batch_size = int(reference.shape[0])
        if batch_size == 0:
            raise ValueError("support batch must not be empty")
        if not bool(mask.reshape(batch_size, -1).any(dim=1).all()):
            raise ValueError("support must contain at least one active element per sample")
    return mask


def project_to_support(
    value: torch.Tensor,
    support: torch.Tensor,
    outside_value: float = -1.0,
) -> torch.Tensor:
    """Project ``value`` onto a strict binary support.

    Component occupancy is represented in ``[-1, 1]``.  Consequently the
    default ``outside_value=-1`` represents guaranteed zero occupancy outside
    measured pore space.
    """

    if not math.isfinite(float(outside_value)):
        raise ValueError(f"outside_value must be finite, got {outside_value}")
    mask = _validate_support(support, value)
    return torch.where(mask, value, torch.full_like(value, float(outside_value)))


class GaussianDiffusion(nn.Module):
    def __init__(self, timesteps: int = 1000) -> None:
        super().__init__()
        betas = cosine_beta_schedule(timesteps)
        alphas = 1.0 - betas
        ac = torch.cumprod(alphas, dim=0)
        self.timesteps = timesteps
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", ac)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(ac))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - ac))

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
        support: torch.Tensor | None = None,
        outside_value: float = -1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        noise = torch.randn_like(x0) if noise is None else noise
        if tuple(noise.shape) != tuple(x0.shape):
            raise ValueError(
                f"noise shape {tuple(noise.shape)} does not match x0 shape {tuple(x0.shape)}"
            )
        if support is not None:
            support_mask = _validate_support(support, x0)
            noise = torch.where(support_mask, noise, torch.zeros_like(noise))
        noisy = extract(self.sqrt_alphas_cumprod, t, x0.shape) * x0 + extract(
            self.sqrt_one_minus_alphas_cumprod, t, x0.shape
        ) * noise
        if support is not None:
            noisy = project_to_support(noisy, support, outside_value)
        return noisy, noise

    def predict_x0(self, xt: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return (xt - extract(self.sqrt_one_minus_alphas_cumprod, t, xt.shape) * noise) / extract(
            self.sqrt_alphas_cumprod, t, xt.shape
        ).clamp_min(1e-6)

    @torch.no_grad()
    def ddim_sample(
        self,
        model: nn.Module,
        shape: tuple[int, ...],
        spatial_condition: torch.Tensor,
        global_condition: torch.Tensor,
        steps: int = 50,
        eta: float = 0.0,
        initial_noise: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        x0_projection: Callable[[torch.Tensor], torch.Tensor] | None = None,
        support: torch.Tensor | None = None,
        outside_value: float = -1.0,
        consume_rng_when_eta_zero: bool = True,
    ) -> torch.Tensor:
        """Sample with DDIM, optionally using an explicit random stream.

        ``initial_noise`` makes an ``eta=0`` trajectory exactly reproducible and
        is useful when several methods must share the same latent carrier.  A
        device-compatible ``generator`` controls both the initial draw (when no
        tensor is supplied) and every stochastic DDIM draw when ``eta > 0``.
        ``x0_projection`` is applied after the ordinary range clamp at every
        denoising step.  When ``support`` is supplied, the initial state, model
        noise prediction, clean prediction, and every next state are restricted
        to it.  Support projection is always applied after ``x0_projection`` so
        that a custom projection cannot reactivate values outside the support.
        The legacy sampler drew step noise even when ``eta=0``.  Set
        ``consume_rng_when_eta_zero=False`` to avoid that otherwise unused draw;
        its default remains ``True`` for backward-compatible RNG behaviour.

        All added arguments are optional, so existing callers retain the original
        sampling behaviour.
        """
        device = spatial_condition.device
        if initial_noise is not None:
            if tuple(initial_noise.shape) != tuple(shape):
                raise ValueError(
                    f"initial_noise shape {tuple(initial_noise.shape)} does not match requested shape {shape}"
                )
            x = initial_noise.detach().clone().to(device=device)
        else:
            x = torch.randn(shape, device=device, generator=generator)
        if support is not None:
            _validate_support(support, x)
            x = project_to_support(x, support, outside_value)
        times = torch.linspace(self.timesteps - 1, 0, steps, device=device).long()
        for i, time in enumerate(times):
            t = torch.full((shape[0],), int(time), device=device, dtype=torch.long)
            pred_noise = model(x, t, spatial_condition, global_condition)
            if tuple(pred_noise.shape) != tuple(x.shape):
                raise ValueError(
                    f"model prediction shape {tuple(pred_noise.shape)} does not match sample shape {tuple(x.shape)}"
                )
            if support is not None:
                support_mask = _validate_support(support, pred_noise)
                pred_noise = torch.where(
                    support_mask, pred_noise, torch.zeros_like(pred_noise)
                )
            x0 = self.predict_x0(x, t, pred_noise).clamp(-1, 1)
            if x0_projection is not None:
                projected = x0_projection(x0)
                if tuple(projected.shape) != tuple(x0.shape):
                    raise ValueError(
                        f"x0_projection changed shape from {tuple(x0.shape)} to {tuple(projected.shape)}"
                    )
                x0 = projected.clamp(-1, 1)
            if support is not None:
                x0 = project_to_support(x0, support, outside_value)
            if i == len(times) - 1:
                x = x0
                break
            next_t = torch.full_like(t, int(times[i + 1]))
            a = extract(self.alphas_cumprod, t, x.shape)
            an = extract(self.alphas_cumprod, next_t, x.shape)
            sigma = eta * torch.sqrt(((1 - an) / (1 - a)) * (1 - a / an)).clamp_min(0)
            direction = torch.sqrt((1 - an - sigma**2).clamp_min(0)) * pred_noise
            if eta != 0.0 or consume_rng_when_eta_zero:
                step_noise = torch.randn(
                    x.shape, device=x.device, dtype=x.dtype, generator=generator
                )
                if support is not None:
                    support_mask = _validate_support(support, step_noise)
                    step_noise = torch.where(
                        support_mask, step_noise, torch.zeros_like(step_noise)
                    )
            else:
                step_noise = torch.zeros_like(x)
            x = torch.sqrt(an) * x0 + direction + sigma * step_noise
            if support is not None:
                x = project_to_support(x, support, outside_value)
        return x


def make_global_condition(stage_id: torch.Tensor, morph: torch.Tensor) -> torch.Tensor:
    stage = torch.nn.functional.one_hot(stage_id, 4).float()
    return torch.cat([stage, morph], dim=1)


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for key, value in model.state_dict().items():
            if not value.dtype.is_floating_point:
                self.shadow[key].copy_(value)
            else:
                self.shadow[key].lerp_(value.detach(), 1.0 - self.decay)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.shadow

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.shadow = state
