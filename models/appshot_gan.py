import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

# AppShot v1 implementation (baseline).


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 1,
        stride: int = 1,
        padding: int | None = None,
        norm: bool = True,
    ):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        layers = [conv]
        if norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AppShotGenerator(nn.Module):
    """
    Conditional generator modeled after the AppShot modulation block:
      - Encode context into a high-channel spatial map h.
      - Use modulation with latent z to rescale/shift h.
      - Single head producing the traffic snapshot.

    Inputs:
        cond_map: [B, C_cond, H, W]
        noise:    [B, noise_dim]
        side:     dict with key "date" or list/1D tensor of weekend flags (0=Mon-Fri, 1=Sat-Sun)
    Outputs:
        traffic:  [B, C_out, H, W]
    """

    def __init__(
        self,
        cond_channels: int,
        out_channels: int,
        image_size: int,
        noise_dim: int = 128,
        base_channels: int = 64,
        time_steps: int = 1,
        cond_dropout: float = 0.02,
    ):
        super().__init__()
        if time_steps <= 1:
            raise ValueError(f"time_steps must be > 1, got {time_steps}")
        if not 0.0 <= float(cond_dropout) < 1.0:
            raise ValueError(f"cond_dropout must be in [0, 1), got {cond_dropout}")
        self.image_size = image_size
        self.noise_dim = noise_dim
        self.time_steps = time_steps
        self.out_channels = out_channels
        enc_channels = base_channels * 8  # 8 * base (e.g., 512 when base=64)
        side_channels = 2

        self.cond_dropout = nn.Dropout2d(p=float(cond_dropout))
        self.cond_encoder = ConvBlock(
            cond_channels,
            enc_channels - side_channels,
            kernel_size=3,
            padding=0,  # shrink spatial dims (e.g., 12->10)
            norm=True,
        )
        self.side_embedding = nn.Embedding(2, side_channels)

        # Modulation: reshape z to [B, noise_dim,1,1] then 1x1 convs to enc_channels
        self.mu_conv = nn.Conv2d(noise_dim, enc_channels, kernel_size=1)
        self.sigma_conv = nn.Conv2d(noise_dim, enc_channels, kernel_size=1)

        # Main head: 4B -> 2B -> 1B -> out
        self.head_main = nn.Sequential(
            ConvBlock(enc_channels, base_channels * 4, kernel_size=1, padding=0, norm=True),
            ConvBlock(base_channels * 4, base_channels * 2, kernel_size=1, padding=0, norm=True),
            ConvBlock(base_channels * 2, base_channels, kernel_size=1, padding=0, norm=True),
            nn.Conv2d(base_channels, out_channels * time_steps, kernel_size=1),
            nn.Tanh(),
        )

        self.apply(_init_weights)

    def forward(self, cond_map: torch.Tensor, noise: torch.Tensor, side=None) -> torch.Tensor:
        b, _, h, w = cond_map.shape

        cond_map = self.cond_dropout(cond_map)
        h_feat = self.cond_encoder(cond_map)  # [B, enc_channels - side_channels, H, W]

        if side is not None:
            if isinstance(side, dict):
                side = side["date"]
            side_idx = torch.as_tensor(side, device=cond_map.device, dtype=torch.long)
            side_vec = self.side_embedding(side_idx)
        else:
            side_vec = torch.zeros(b, self.side_embedding.embedding_dim, device=cond_map.device)

        side_map = side_vec.view(b, -1, 1, 1).expand(-1, -1, h_feat.shape[-2], h_feat.shape[-1])
        h_feat = torch.cat([h_feat, side_map], dim=1)  # [B, enc_channels, H, W]

        z_map = noise.view(b, -1, 1, 1)
        mu = self.mu_conv(z_map)
        sigma = self.sigma_conv(z_map)
        sigma = F.softplus(sigma)  # keep positive

        mod = sigma * (h_feat - mu)

        traffic = self.head_main(mod)  # [B, out_channels * time_steps, H', W']
        b2, ct, hh, ww = traffic.shape
        expected = self.out_channels * self.time_steps
        if ct != expected:
            raise RuntimeError(f"Unexpected channel count: got {ct}, expected {expected}")
        return traffic.view(b2, self.out_channels, self.time_steps, hh, ww)


class Discriminator(nn.Module):
    """
    Shared discriminator architecture, kept intentionally lighter than the generator.
    """

    def __init__(self, in_channels: int, base_channels: int):
        super().__init__()
        c = base_channels
        self.model = nn.Sequential(
            # 12x12 -> 5x5
            ConvBlock(in_channels, c, kernel_size=3, stride=2, padding=0, norm=False),
            # 5x5 -> 3x3 (lighter: 1x1 conv + stride)
            ConvBlock(c, c * 2, kernel_size=1, stride=2, padding=0, norm=True),
        )
        # Output spatial dim can vary slightly with input size, so pool to 3x3
        self.pool = nn.AdaptiveAvgPool2d((3, 3))
        self.fc = nn.Linear(c * 2 * 3 * 3, 1)
        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.model(x)
        h = self.pool(h)
        h = h.view(h.size(0), -1)
        # Return raw logit; BCEWithLogitsLoss expected upstream
        return self.fc(h)


class AppShotGAN(nn.Module):
    """
    Bundle generator and discriminators for convenience.
    """

    def __init__(
        self,
        cond_channels: int,
        service_channels: int,
        image_size: int,
        noise_dim: int = 128,
        gen_channels: int = 128,
        disc_channels: int = 4,
        time_steps: int = 1,
        cond_dropout: float = 0.02,
    ):
        super().__init__()
        self.generator = AppShotGenerator(
            cond_channels=cond_channels,
            out_channels=service_channels,
            image_size=image_size,
            noise_dim=noise_dim,
            base_channels=gen_channels,
            time_steps=time_steps,
            cond_dropout=cond_dropout,
        )
        self.patch_disc = Discriminator(
            in_channels=service_channels + cond_channels,
            base_channels=disc_channels,
        )
        self.total_disc = Discriminator(
            in_channels=1 + cond_channels,
            base_channels=disc_channels,
        )

    def forward(self, cond_map: torch.Tensor, noise: torch.Tensor, side=None) -> torch.Tensor:
        return self.generator(cond_map, noise, side)
