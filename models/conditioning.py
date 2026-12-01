import torch.nn as nn
from torchvision.transforms.functional import center_crop

from models.residual_blocks import Conv2d, silu


class CondProjection(nn.Module):
    """
    Project static INSEE raster context to the denoiser conditioning width.

    See Paper Methodology for the d+4 contextual patch and Appendix C
    for the selected 2x Conv 3x3 + Conv 1x1 projection.
    """

    VALID_VARIANTS = {"no_bottleneck", "bottleneck", "legacy"}

    def __init__(self, cond_dims, out_channels, variant="no_bottleneck"):
        super().__init__()
        if variant not in self.VALID_VARIANTS:
            raise ValueError(
                f"cond_projection_variant must be one of {sorted(self.VALID_VARIANTS)}, got {variant!r}"
            )
        if variant == "bottleneck" and out_channels < 2:
            raise ValueError(f"bottleneck condition projection requires out_channels >= 2, got {out_channels}")
        self.variant = variant
        self.dims = self._build_dims(cond_dims, out_channels, variant)
        self.cond_projection_dims = " -> ".join(str(dim) for dim in self.dims)

        if variant == "bottleneck":
            hidden_channels = 256
            self.conv1 = Conv2d(cond_dims, hidden_channels, kernel_size=3, padding=0)
            self.conv2 = Conv2d(hidden_channels, 128, kernel_size=3, padding=0)
            self.conv3 = Conv2d(128, out_channels // 2, kernel_size=3, padding=0)
            self.conv4 = Conv2d(out_channels // 2, out_channels, kernel_size=3, padding=0)
            self.crop_margin = 8
        else:
            self.conv1 = Conv2d(cond_dims, 256, kernel_size=3, padding=0)
            self.conv2 = Conv2d(256, 128, kernel_size=3, padding=0)
            self.conv3 = Conv2d(128, out_channels, kernel_size=1, padding=0)
            self.conv4 = None
            self.crop_margin = 4

    @staticmethod
    def _build_dims(cond_dims, out_channels, variant):
        if variant == "bottleneck":
            return [cond_dims, 256, 128, out_channels // 2, out_channels]
        return [cond_dims, 256, 128, out_channels]

    def forward(self, x, target_hw):
        target_h, target_w = target_hw
        if x.shape[-2] < target_h + self.crop_margin or x.shape[-1] < target_w + self.crop_margin:
            raise ValueError(
                f"condition spatial shape {tuple(x.shape[-2:])} is too small for target {(target_h, target_w)}"
            )
        # Paper Methodology: keep the centered contextual window that unpadded convs reduce to the traffic patch support.
        x = center_crop(x, [target_h + self.crop_margin, target_w + self.crop_margin])
        x = silu(self.conv1(x))
        x = silu(self.conv2(x))
        x = silu(self.conv3(x))
        if self.conv4 is not None:
            x = silu(self.conv4(x))
        return x
