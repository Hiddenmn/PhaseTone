"""Small Gaussian--categorical image/label baseline, not a new method.

The forward kernels factor given the previous pair. A single denoiser sees both
noisy fields and predicts image noise and clean categorical probabilities. The
categorical posterior uses the multinomial soft-x0 parameterization used in GCDP.
This is an independent small-network reimplementation, not its official model.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from poreaug.diffusion import cosine_beta_schedule
from poreaug.models import ConditionalDiffusionUNet


def as_onehot(labels: torch.Tensor, classes: int) -> torch.Tensor:
    return F.one_hot(labels.long(), classes).permute(0, 3, 1, 2).float()


class JointPairUNet(nn.Module):
    def __init__(self, classes=7, base=32):
        super().__init__()
        self.classes = classes
        self.network = ConditionalDiffusionUNet(1 + classes, 0, 8, base)

    def forward(self, image, labels, time, condition):
        noisy = torch.cat((image, 2 * as_onehot(labels, self.classes) - 1), dim=1)
        empty = noisy[:, :0]
        output = self.network(noisy, time, empty, condition)
        return output[:, :1].float(), output[:, 1:].float()


class JointPairProcess(nn.Module):
    def __init__(self, timesteps=200, classes=7):
        super().__init__()
        self.timesteps, self.classes = timesteps, classes
        betas = cosine_beta_schedule(timesteps)
        self.register_buffer('alpha_bar', torch.cat((torch.ones(1), (1-betas).cumprod(0))))

    def coefficient(self, t):
        return self.alpha_bar[t].reshape(-1, 1, 1, 1)

    def marginal(self, clean_prob, t):
        a = self.coefficient(t)
        return a * clean_prob + (1-a) / self.classes

    def posterior(self, clean_prob, noisy_labels, t, previous=None):
        """q(y_s|y_t,y_0); soft clean_prob defines the model parameterization.

        Exact for a clean one-hot vector. Soft-x0 substitution is deliberately
        not described as the exact mixture of clean-label-conditioned posteriors.
        t and s index alpha_bar including the clean state at zero.
        """
        previous = t-1 if previous is None else previous
        a, ap = self.coefficient(t), self.coefficient(previous)
        ratio = a / ap
        likelihood = ratio * as_onehot(noisy_labels, self.classes) + (1-ratio) / self.classes
        prior = ap * clean_prob + (1-ap) / self.classes
        probability = prior * likelihood
        return probability / probability.sum(1, keepdim=True).clamp_min(1e-30)

    def corrupt(self, image, labels, time, generator):
        a = self.coefficient(time)
        noise = torch.randn(image.shape, device=image.device, generator=generator)
        noisy_image = a.sqrt() * image + (1-a).sqrt() * noise
        keep = torch.rand(labels.shape, device=image.device, generator=generator) < a[:, 0]
        replacement = torch.randint(self.classes, labels.shape, device=image.device, generator=generator)
        return noisy_image, torch.where(keep, labels, replacement), noise

    def loss(self, predicted_noise, logits, noise, clean_labels, noisy_labels, time):
        clean_prob = as_onehot(clean_labels, self.classes)
        target = self.posterior(clean_prob, noisy_labels, time)
        predicted = self.posterior(logits.softmax(1), noisy_labels, time)
        kl = (target * (target.clamp_min(1e-30).log()-predicted.clamp_min(1e-30).log())).sum(1)
        nll = -predicted.clamp_min(1e-30).log().gather(1, clean_labels[:, None]).squeeze(1)
        term = torch.where((time == 1)[:, None, None], nll, kl)
        # Pixel-summed VLB divided by log(2)*K*H*W, as in the GCDP code.
        # The parameter-independent terminal prior is omitted from optimization.
        categorical = term.mean() * self.timesteps / (math.log(2)*self.classes)
        continuous = F.mse_loss(predicted_noise, noise)
        return continuous + categorical, continuous, categorical

    @staticmethod
    def categorical_draw(probability, generator):
        u = torch.rand(probability[:, 0].shape, device=probability.device, generator=generator)
        return (u[:, None] > probability.cumsum(1)).sum(1).clamp_max(probability.shape[1]-1)

    @torch.no_grad()
    def sample(self, model, condition, size, generator, keep_times=()):
        device = condition.device
        n = len(condition)
        image = torch.randn((n, 1, size, size), device=device, generator=generator)
        labels = torch.randint(self.classes, (n, size, size), device=device, generator=generator)
        retained = {}
        for t_value in range(self.timesteps, 0, -1):
            t = torch.full((n,), t_value, dtype=torch.long, device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                noise, logits = model(image, labels, t, condition)
            a, ap = self.coefficient(t), self.coefficient(t-1)
            alpha = a / ap
            beta = 1-alpha
            x0 = ((image-(1-a).sqrt()*noise)/a.sqrt()).clamp(-1, 1)
            mean = ap.sqrt()*beta/(1-a)*x0 + alpha.sqrt()*(1-ap)/(1-a)*image
            variance = beta*(1-ap)/(1-a)
            next_labels = self.categorical_draw(self.posterior(logits.softmax(1), labels, t), generator)
            if t_value > 1:
                image = mean + variance.sqrt() * torch.randn(image.shape, device=device, generator=generator)
            else:
                image = x0
            labels = next_labels
            if t_value-1 in keep_times:
                retained[str(t_value-1)] = (image.detach().cpu().numpy(), labels.cpu().numpy())
        return image, labels, retained
