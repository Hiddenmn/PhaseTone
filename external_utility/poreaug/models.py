from __future__ import annotations

import torch
from torch import nn
import math


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        groups = min(8, out_ch)
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 8, base: int = 32) -> None:
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.enc4 = ConvBlock(base * 4, base * 8)
        self.bottleneck = ConvBlock(base * 8, base * 16)
        self.pool = nn.MaxPool2d(2)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, 2)
        self.dec4 = ConvBlock(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2)
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.dec1 = ConvBlock(base * 2, base)
        self.head = nn.Conv2d(base, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class AttentionGate(nn.Module):
    def __init__(self, skip_ch: int, gate_ch: int, inter_ch: int) -> None:
        super().__init__()
        self.skip_proj = nn.Sequential(nn.Conv2d(skip_ch, inter_ch, 1, bias=False), nn.GroupNorm(min(8, inter_ch), inter_ch))
        self.gate_proj = nn.Sequential(nn.Conv2d(gate_ch, inter_ch, 1, bias=False), nn.GroupNorm(min(8, inter_ch), inter_ch))
        self.psi = nn.Sequential(nn.SiLU(inplace=True), nn.Conv2d(inter_ch, 1, 1), nn.Sigmoid())

    def forward(self, skip: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if gate.shape[-2:] != skip.shape[-2:]:
            gate = nn.functional.interpolate(gate, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        alpha = self.psi(self.skip_proj(skip) + self.gate_proj(gate))
        return skip * alpha


class AttentionUNet(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 8, base: int = 32) -> None:
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.enc4 = ConvBlock(base * 4, base * 8)
        self.bottleneck = ConvBlock(base * 8, base * 16)
        self.pool = nn.MaxPool2d(2)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, 2)
        self.att4 = AttentionGate(base * 8, base * 8, base * 4)
        self.dec4 = ConvBlock(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2)
        self.att3 = AttentionGate(base * 4, base * 4, base * 2)
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.att2 = AttentionGate(base * 2, base * 2, base)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.att1 = AttentionGate(base, base, max(1, base // 2))
        self.dec1 = ConvBlock(base * 2, base)
        self.head = nn.Conv2d(base, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        u4 = self.up4(b)
        d4 = self.dec4(torch.cat([u4, self.att4(e4, u4)], dim=1))
        u3 = self.up3(d4)
        d3 = self.dec3(torch.cat([u3, self.att3(e3, u3)], dim=1))
        u2 = self.up2(d3)
        d2 = self.dec2(torch.cat([u2, self.att2(e2, u2)], dim=1))
        u1 = self.up1(d2)
        d1 = self.dec1(torch.cat([u1, self.att1(e1, u1)], dim=1))
        return self.head(d1)


class ASPP(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, rates: tuple[int, ...] = (1, 2, 4, 8)) -> None:
        super().__init__()
        branches = []
        for rate in rates:
            if rate == 1:
                branches.append(nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.GroupNorm(min(8, out_ch), out_ch), nn.SiLU(inplace=True)))
            else:
                branches.append(nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=rate, dilation=rate, bias=False), nn.GroupNorm(min(8, out_ch), out_ch), nn.SiLU(inplace=True)))
        self.branches = nn.ModuleList(branches)
        self.image_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.SiLU(inplace=True))
        self.project = nn.Sequential(nn.Conv2d(out_ch * (len(rates) + 1), out_ch, 1, bias=False), nn.GroupNorm(min(8, out_ch), out_ch), nn.SiLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.image_pool(x)
        pooled = nn.functional.interpolate(pooled, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.project(torch.cat([*[branch(x) for branch in self.branches], pooled], dim=1))


class DeepLabV3PlusSmall(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 8, base: int = 32) -> None:
        super().__init__()
        self.stem = ConvBlock(in_channels, base)
        self.pool = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.enc4 = ConvBlock(base * 4, base * 8)
        self.aspp = ASPP(base * 8, base * 4)
        self.low_proj = nn.Sequential(nn.Conv2d(base * 2, base, 1, bias=False), nn.GroupNorm(min(8, base), base), nn.SiLU(inplace=True))
        self.decoder = ConvBlock(base * 5, base * 2)
        self.head = nn.Conv2d(base * 2, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]
        e1 = self.stem(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        h = self.aspp(e4)
        h = nn.functional.interpolate(h, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        h = self.decoder(torch.cat([h, self.low_proj(e2)], dim=1))
        h = nn.functional.interpolate(h, size=input_size, mode="bilinear", align_corners=False)
        return self.head(h)


def build_segmentation_model(name: str, in_channels: int = 1, num_classes: int = 8, base: int = 32) -> nn.Module:
    normalized = name.lower().replace("-", "_")
    if normalized == "unet":
        return UNet(in_channels, num_classes, base)
    if normalized in {"attention_unet", "attunet"}:
        return AttentionUNet(in_channels, num_classes, base)
    if normalized in {"deeplabv3plus", "deeplabv3_plus", "deeplab"}:
        return DeepLabV3PlusSmall(in_channels, num_classes, base)
    raise ValueError(f"Unknown segmentation model: {name}")


class DiceCELoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor, num_classes: int = 8) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(logits, target, weight=self.class_weights)
        prob = logits.softmax(1)
        one_hot = nn.functional.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        intersection = (prob * one_hot).sum(dims)
        denominator = prob.sum(dims) + one_hot.sum(dims)
        dice = (2 * intersection + 1.0) / (denominator + 1.0)
        weighted_dice = (dice * self.class_weights).sum() / self.class_weights.sum()
        return ce + (1.0 - weighted_dice)


def timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=timesteps.device) / max(1, half - 1))
    args = timesteps.float()[:, None] * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2:
        emb = nn.functional.pad(emb, (0, 1))
    return emb


class DiffusionResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, emb_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(8, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb = nn.Linear(emb_dim, out_ch)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(nn.functional.silu(self.norm1(x)))
        h = h + self.emb(nn.functional.silu(emb))[:, :, None, None]
        h = self.conv2(nn.functional.silu(self.norm2(h)))
        return h + self.skip(x)


class ConditionalDiffusionUNet(nn.Module):
    """Compact conditional denoiser for semantic-layout and grayscale diffusion."""

    def __init__(self, target_channels: int, condition_channels: int, global_dim: int = 10, base: int = 32) -> None:
        super().__init__()
        self.target_channels = target_channels
        self.condition_channels = condition_channels
        emb_dim = base * 4
        self.time_mlp = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.global_mlp = nn.Sequential(nn.Linear(global_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.input = nn.Conv2d(target_channels + condition_channels, base, 3, padding=1)
        self.b1 = DiffusionResBlock(base, base, emb_dim)
        self.down1 = nn.Conv2d(base, base * 2, 4, 2, 1)
        self.b2 = DiffusionResBlock(base * 2, base * 2, emb_dim)
        self.down2 = nn.Conv2d(base * 2, base * 4, 4, 2, 1)
        self.b3 = DiffusionResBlock(base * 4, base * 4, emb_dim)
        self.down3 = nn.Conv2d(base * 4, base * 8, 4, 2, 1)
        self.mid1 = DiffusionResBlock(base * 8, base * 8, emb_dim)
        self.mid2 = DiffusionResBlock(base * 8, base * 8, emb_dim)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 4, 2, 1)
        self.u3 = DiffusionResBlock(base * 8, base * 4, emb_dim)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1)
        self.u2 = DiffusionResBlock(base * 4, base * 2, emb_dim)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 4, 2, 1)
        self.u1 = DiffusionResBlock(base * 2, base, emb_dim)
        self.out = nn.Sequential(nn.GroupNorm(min(8, base), base), nn.SiLU(), nn.Conv2d(base, target_channels, 3, padding=1))

    def forward(self, noisy: torch.Tensor, timesteps: torch.Tensor, spatial_condition: torch.Tensor, global_condition: torch.Tensor) -> torch.Tensor:
        emb_dim = self.time_mlp[0].in_features
        emb = self.time_mlp(timestep_embedding(timesteps, emb_dim)) + self.global_mlp(global_condition)
        h1 = self.b1(self.input(torch.cat([noisy, spatial_condition], dim=1)), emb)
        h2 = self.b2(self.down1(h1), emb)
        h3 = self.b3(self.down2(h2), emb)
        h = self.mid2(self.mid1(self.down3(h3), emb), emb)
        h = self.u3(torch.cat([self.up3(h), h3], dim=1), emb)
        h = self.u2(torch.cat([self.up2(h), h2], dim=1), emb)
        h = self.u1(torch.cat([self.up1(h), h1], dim=1), emb)
        return self.out(h)
