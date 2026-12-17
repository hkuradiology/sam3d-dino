"""XRayWizard-style 2-D X-ray to 3-D lung reconstruction model.

This module follows the architecture described in:

    Shi et al., "XRayWizard: Reconstructing 3-D lung surfaces from a single
    2-D chest x-ray image via Vision Transformer", Medical Physics, 2023.

The paper specifies a ViT encoder with three transformer blocks, pooling after
each block, a transpose layer that forms a ``1024 x 4 x 4 x 4`` feature volume,
and a 3-D deconvolution decoder that outputs a binary ``1 x 64 x 64 x 64`` lung.
It also uses 64 patch discriminators over ``16 x 16 x 16`` output patches for
the GAN term.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class XRayWizardTransformerBlock(nn.Module):
    """Transformer encoder block used by XRayWizard."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.norm_attn = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop_attn = nn.Dropout(dropout)
        self.norm_ff = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(
            self.norm_attn(tokens),
            self.norm_attn(tokens),
            self.norm_attn(tokens),
            need_weights=False,
        )
        tokens = tokens + self.drop_attn(attn_out)
        return tokens + self.ff(self.norm_ff(tokens))


class XRayWizardEncoder(nn.Module):
    """Patch embedding + three ViT blocks with pooling after each block."""

    def __init__(
        self,
        image_size: int = 256,
        patch_size: int = 8,
        in_channels: int = 1,
        embed_dim: int = 256,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        depth: int = 3,
        latent_channels: int = 1024,
        latent_size: int = 4,
        demo_dim: int | None = None,
    ):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        if depth != 3:
            raise ValueError("XRayWizard uses exactly three ViT blocks")

        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.grid_size = self.image_size // self.patch_size
        self.embed_dim = int(embed_dim)
        self.latent_channels = int(latent_channels)
        self.latent_size = int(latent_size)
        self.demo_dim = demo_dim

        if self.grid_size // (2 ** depth) != self.latent_size:
            raise ValueError(
                "image_size / patch_size must become latent_size after three "
                "2x pooling layers"
            )

        self.patch_embed = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.pos_embed = nn.Parameter(
            torch.empty(1, self.grid_size * self.grid_size, embed_dim)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.demo_embed = nn.Linear(demo_dim, embed_dim) if demo_dim else None
        self.blocks = nn.ModuleList([
            XRayWizardTransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.out_norm = nn.LayerNorm(embed_dim)
        self.to_volume = nn.Conv2d(embed_dim, latent_channels * latent_size, 1)

    def _tokens_to_map(
        self,
        tokens: torch.Tensor,
        height: int,
        width: int,
    ) -> torch.Tensor:
        b, _, c = tokens.shape
        return tokens.transpose(1, 2).reshape(b, c, height, width)

    def _map_to_tokens(self, feature_map: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feature_map.shape
        return feature_map.reshape(b, c, h * w).transpose(1, 2)

    def forward(
        self,
        xray: torch.Tensor,
        demographics: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if xray.shape[-2:] != (self.image_size, self.image_size):
            xray = F.interpolate(
                xray,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )

        feature_map = self.patch_embed(xray)
        tokens = self._map_to_tokens(feature_map) + self.pos_embed
        height = width = self.grid_size

        for block in self.blocks:
            if self.demo_embed is not None and demographics is not None:
                demo_token = self.demo_embed(demographics).unsqueeze(1)
                tokens = torch.cat([demo_token, tokens], dim=1)
                tokens = block(tokens)[:, 1:]
            else:
                tokens = block(tokens)
            feature_map = self._tokens_to_map(tokens, height, width)
            feature_map = self.pool(feature_map)
            height //= 2
            width //= 2
            tokens = self._map_to_tokens(feature_map)

        tokens = self.out_norm(tokens)
        feature_map = self._tokens_to_map(tokens, self.latent_size, self.latent_size)
        volume = self.to_volume(feature_map)
        b, _, h, w = volume.shape
        return volume.view(
            b,
            self.latent_channels,
            self.latent_size,
            h,
            w,
        ).contiguous()


def _deconv_block(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int,
    padding: int,
) -> nn.Sequential:
    return nn.Sequential(
        nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        ),
        nn.BatchNorm3d(out_channels),
        nn.ReLU(inplace=True),
    )


class XRayWizardDecoder(nn.Module):
    """3-D deconvolution decoder from ``1024 x 4^3`` to ``1 x 64^3``."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            _deconv_block(1024, 512, kernel_size=1, stride=1, padding=0),
            _deconv_block(512, 512, kernel_size=4, stride=2, padding=1),
            _deconv_block(512, 256, kernel_size=3, stride=1, padding=1),
            _deconv_block(256, 256, kernel_size=4, stride=2, padding=1),
            _deconv_block(256, 128, kernel_size=3, stride=1, padding=1),
            _deconv_block(128, 128, kernel_size=4, stride=2, padding=1),
            _deconv_block(128, 64, kernel_size=3, stride=1, padding=1),
            _deconv_block(64, 64, kernel_size=4, stride=2, padding=1),
            nn.Conv3d(64, 1, kernel_size=1),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.net(latent)


class XRayWizard(nn.Module):
    """ViT encoder-decoder for single-view 3-D lung reconstruction."""

    def __init__(
        self,
        image_size: int = 256,
        patch_size: int = 8,
        embed_dim: int = 256,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        demo_dim: int | None = None,
    ):
        super().__init__()
        self.encoder = XRayWizardEncoder(
            image_size=image_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            demo_dim=demo_dim,
        )
        self.decoder = XRayWizardDecoder()

    def forward(
        self,
        xray: torch.Tensor,
        demographics: torch.Tensor | None = None,
    ) -> torch.Tensor:
        latent = self.encoder(xray, demographics)
        return self.decoder(latent)

    def trainable_parameters(self):
        return self.parameters()

    @torch.no_grad()
    def count_parameters(self) -> dict[str, int]:
        return {
            "encoder": sum(p.numel() for p in self.encoder.parameters()),
            "decoder": sum(p.numel() for p in self.decoder.parameters()),
            "total": sum(p.numel() for p in self.parameters()),
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }


class XRayPatchDiscriminator(nn.Module):
    """One conditional discriminator for a ``16 x 16 x 16`` lung patch."""

    def __init__(self, condition_dim: int = 64):
        super().__init__()
        self.patch_net = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(8, 16, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(16, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool3d(1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(32 + condition_dim, 64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, patch: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        patch_features = self.patch_net(patch).flatten(1)
        return self.classifier(torch.cat([patch_features, condition], dim=1))


class XRayWizardPatchDiscriminators(nn.Module):
    """The paper's 64 conditional patch discriminators over ``16^3`` patches."""

    def __init__(self, patch_size: int = 16, condition_dim: int = 64):
        super().__init__()
        if 64 % patch_size != 0:
            raise ValueError("patch_size must divide the 64^3 output volume")
        self.patch_size = int(patch_size)
        self.grid_size = 64 // self.patch_size
        n_discriminators = self.grid_size ** 3

        self.conditioner = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=7, stride=4, padding=3, bias=False),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, 32, kernel_size=5, stride=4, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, condition_dim, kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d(1),
        )
        self.discriminators = nn.ModuleList([
            XRayPatchDiscriminator(condition_dim=condition_dim)
            for _ in range(n_discriminators)
        ])

    def _patches(self, volume: torch.Tensor) -> list[torch.Tensor]:
        patch_size = self.patch_size
        patches = []
        for z in range(self.grid_size):
            z0 = z * patch_size
            for y in range(self.grid_size):
                y0 = y * patch_size
                for x in range(self.grid_size):
                    x0 = x * patch_size
                    patches.append(
                        volume[
                            :,
                            :,
                            z0:z0 + patch_size,
                            y0:y0 + patch_size,
                            x0:x0 + patch_size,
                        ]
                    )
        return patches

    def forward(self, xray: torch.Tensor, volume: torch.Tensor) -> torch.Tensor:
        if xray.shape[-2:] != (256, 256):
            xray = F.interpolate(
                xray,
                size=(256, 256),
                mode="bilinear",
                align_corners=False,
            )
        condition = self.conditioner(xray).flatten(1)
        logits = [disc(patch, condition) for disc, patch in zip(
            self.discriminators,
            self._patches(volume),
        )]
        return torch.stack(logits, dim=1).squeeze(-1)


def xraywizard_bce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Paper reconstruction term: binary cross entropy over the output volume."""
    return F.binary_cross_entropy_with_logits(logits, target)


def xraywizard_gan_loss(
    discriminator_logits: torch.Tensor,
    real: bool,
) -> torch.Tensor:
    target = torch.ones_like(discriminator_logits) if real else torch.zeros_like(
        discriminator_logits
    )
    return F.binary_cross_entropy_with_logits(discriminator_logits, target)


@torch.no_grad()
def xraywizard_dice_score(
    logits: torch.Tensor,
    target: torch.Tensor,
    thresh: float = 0.5,
    eps: float = 1.0,
) -> float:
    pred = (torch.sigmoid(logits) > thresh).float()
    inter = (pred * target).sum(dim=(1, 2, 3, 4))
    union = pred.sum(dim=(1, 2, 3, 4)) + target.sum(dim=(1, 2, 3, 4))
    return float(((2.0 * inter + eps) / (union + eps)).mean())


def initialise_xraywizard(module: nn.Module) -> None:
    """Lightweight initialization for modules not covered by PyTorch defaults."""
    for child in module.modules():
        if isinstance(child, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose3d)):
            nn.init.kaiming_normal_(child.weight, a=math.sqrt(5))
            if child.bias is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(child.weight)
                bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                nn.init.uniform_(child.bias, -bound, bound)
        elif isinstance(child, (nn.BatchNorm2d, nn.BatchNorm3d)):
            nn.init.ones_(child.weight)
            nn.init.zeros_(child.bias)