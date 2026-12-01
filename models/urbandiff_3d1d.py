import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt

from models.residual_blocks import (
    BidirectionalConv3d,
    Conv3d,
    Conv2d,
    append_activation_ratios,
    append_glu_branch_stats,
    append_output_projection_weight_stats,
    silu,
)
from models.conditioning import CondProjection


class DiffusionEmbedding(nn.Module):
    """DiffWave-style diffusion embedding used by the UrbanDiff denoiser."""

    def __init__(self, max_steps):
        super().__init__()
        self.register_buffer("embedding", self._build_embedding(max_steps), persistent=False)
        self.projection1 = nn.Linear(128, 512)
        self.projection2 = nn.Linear(512, 512)

    def forward(self, diffusion_step):
        if diffusion_step.dtype in [torch.int32, torch.int64]:
            x = self.embedding[diffusion_step]
        else:
            x = self._lerp_embedding(diffusion_step)
        x = self.projection1(x)
        x = silu(x)
        x = self.projection2(x)
        x = silu(x)
        return x

    def _lerp_embedding(self, t):
        low_idx = torch.floor(t).long()
        high_idx = torch.ceil(t).long()
        low = self.embedding[low_idx]
        high = self.embedding[high_idx]
        return low + (high - low) * (t - low_idx)

    def _build_embedding(self, max_steps):
        steps = torch.arange(max_steps).unsqueeze(1)
        dims = torch.arange(64).unsqueeze(0)
        table = steps * 10.0 ** (dims * 4.0 / 63.0)
        table = torch.cat([torch.sin(table), torch.cos(table)], dim=1)
        return table


class UrbanDiff3D1DResidualBlock(nn.Module):
    """
    DiffWave3D1D residual block adapted for UrbanDiff.

    See Paper Methodology: the block combines temporal 1D and spatio-temporal
    3D branches, with contextual conditioning injected before the gated activations.
    """

    def __init__(self, residual_channels, condition_channels, dilation):
        super().__init__()
        if residual_channels % 2 != 0:
            raise ValueError(f"residual_channels must be even, got {residual_channels}")
        self.residual_channels = int(residual_channels)
        self.condition_channels = int(condition_channels)

        self.dilated_conv_3d = BidirectionalConv3d(
            residual_channels // 2,
            residual_channels,
            3,
            padding=dilation,
            dilation=dilation,
        )
        self.dilated_conv_1d = BidirectionalConv3d(
            residual_channels // 2,
            residual_channels,
            (3, 1, 1),
            padding=(dilation[0], 0, 0),
            dilation=dilation,
        )
        self.diffusion_projection = nn.Linear(512, residual_channels)
        self.conditioner_projection = Conv2d(condition_channels, 2 * residual_channels, kernel_size=1)
        self.output_projection = Conv3d(residual_channels, 2 * residual_channels, 1)

    def forward(self, x, diffusion_step, cond_with_side, stats_sink=None, layer_idx=None):
        B = x.shape[0]
        diffusion_add = self.diffusion_projection(diffusion_step).view(B, -1, 1, 1, 1)
        x_with_diffusion = x + diffusion_add

        # Paper Methodology: split channels between 3D local spatial-temporal and 1D temporal branches.
        y1, y2 = torch.chunk(x_with_diffusion, 2, dim=1)
        y1 = self.dilated_conv_3d(y1)
        y2 = self.dilated_conv_1d(y2)

        # Paper Methodology: contextual features are projected per residual block before the GLU gates.
        conditioner = self.conditioner_projection(cond_with_side)
        cond1, cond2 = torch.chunk(conditioner, 2, dim=1)
        y1 = y1 + cond1.unsqueeze(2)
        y2 = y2 + cond2.unsqueeze(2)

        gate1, filter1 = torch.chunk(y1, 2, dim=1)
        y1 = torch.sigmoid(gate1) * torch.tanh(filter1)

        gate2, filter2 = torch.chunk(y2, 2, dim=1)
        y2 = torch.sigmoid(gate2) * torch.tanh(filter2)

        if stats_sink is not None:
            row = {"layer": int(layer_idx) if layer_idx is not None else -1}
            append_glu_branch_stats(row, "3d", gate1, y1)
            append_glu_branch_stats(row, "1d", gate2, y2)
            append_activation_ratios(row, ("3d", "1d"))
            c = self.residual_channels // 2
            append_output_projection_weight_stats(
                row,
                self.output_projection,
                (("3d", 0, c), ("1d", c, 2 * c)),
            )
            stats_sink.append(row)

        y = torch.cat([y1, y2], dim=1)
        y = self.output_projection(y)
        residual, skip = torch.chunk(y, 2, dim=1)
        return (x + residual) / sqrt(2.0), skip


class UrbanDiff3D1D(nn.Module):
    """
    UrbanDiff denoiser used in the main experiments.

    See Paper Methodology for the DiffWave3D1D adaptation and Appendix C
    for the selected depth and conditioning projection.
    """

    def __init__(
        self,
        input_channels,
        sequence_length,
        residual_layers,
        residual_channels,
        dilation_cycle_length,
        noise_schedule,
        block_type,
        device,
        cond_dims=1508,
        condition_dropout=0.0,
        cond_projection_variant="no_bottleneck",
        disable_side_conditioning=False,
    ):
        super().__init__()
        if block_type != "urbandiff_3d1d":
            raise ValueError(f"UrbanDiff3D1D only supports block_type='urbandiff_3d1d', got {block_type}")
        if residual_channels % 2 != 0:
            raise ValueError(f"residual_channels must be even, got {residual_channels}")

        self.block_type = block_type
        self.diffusion_embedding = DiffusionEmbedding(len(noise_schedule))
        self.device = device
        self.cond_dims = cond_dims
        self.residual_channels = residual_channels
        self.condition_channels = 2 * residual_channels
        self.disable_side_conditioning = bool(disable_side_conditioning)
        self.DoW_embedding = None if self.disable_side_conditioning else nn.Embedding(2, 2)
        self.condition_dropout = nn.Dropout2d(condition_dropout) if condition_dropout > 0 else nn.Identity()

        cond_out_channels = self.condition_channels if self.disable_side_conditioning else self.condition_channels - 2
        self.CondProjection = CondProjection(cond_dims, cond_out_channels, variant=cond_projection_variant)
        self.cond_projection_variant = cond_projection_variant
        self.cond_projection_dims = self.CondProjection.cond_projection_dims

        self.T = sequence_length
        self.input_projection = Conv3d(input_channels, residual_channels, 1)
        # Appendix C selects the residual depth and dilation cycle used here.
        self.residual_layers = nn.ModuleList(
            [
                UrbanDiff3D1DResidualBlock(
                    residual_channels=residual_channels,
                    condition_channels=self.condition_channels,
                    dilation=(2 ** (i % dilation_cycle_length), 1, 1),
                )
                for i in range(residual_layers)
            ]
        )
        self.skip_projection = Conv3d(residual_channels, residual_channels, 1)
        self.output_projection = Conv3d(residual_channels, input_channels, 1)
        nn.init.zeros_(self.output_projection.weight)
        self._collect_branch_stats = False
        self.last_branch_stats = None

    def set_branch_stats_collection(self, enabled: bool):
        self._collect_branch_stats = bool(enabled)
        if self._collect_branch_stats:
            self.last_branch_stats = None

    def pop_branch_stats(self):
        stats = self.last_branch_stats
        self.last_branch_stats = None
        return stats

    def forward(self, x, diffusion_step, condition=None, side=None):
        B, C, T, H, W = x.shape
        if T != self.T:
            raise ValueError(f"T from input {T} != self.T {self.T}")

        if condition is not None:
            assert condition.shape[1] == self.cond_dims, (
                f"condition channels={condition.shape[1]} != expected {self.cond_dims}"
            )

        x = self.input_projection(x)
        x = F.relu(x)
        diffusion_step = self.diffusion_embedding(diffusion_step)

        if condition is None:
            condition = torch.zeros(B, self.cond_dims, H, W, device=self.device)
        else:
            condition = condition.to(self.device)
        condition = self.condition_dropout(condition)

        # Paper Methodology: project the static INSEE raster context onto the traffic patch grid.
        embedded_condition = self.CondProjection(condition, target_hw=(H, W))
        if self.disable_side_conditioning:
            cond_with_side = embedded_condition
        else:
            if (side is not None) and ("date" in side) and (side["date"] is not None):
                dow_idx = torch.tensor(side["date"], device=self.device, dtype=torch.long)
                dow = self.DoW_embedding(dow_idx)
            else:
                dow = torch.zeros(B, 2, device=self.device)
            dow_map = dow.view(B, 2, 1, 1).expand(-1, -1, H, W)
            cond_with_side = torch.cat([embedded_condition, dow_map], dim=1)

        stats_rows = [] if self._collect_branch_stats else None
        skip = None
        for layer_idx, layer in enumerate(self.residual_layers):
            x, skip_connection = layer(
                x,
                diffusion_step,
                cond_with_side,
                stats_sink=stats_rows,
                layer_idx=layer_idx,
            )
            skip = skip_connection if skip is None else skip + skip_connection
        if stats_rows is not None:
            self.last_branch_stats = {"rows": stats_rows}

        x = skip / sqrt(len(self.residual_layers))
        x = self.skip_projection(x)
        x = F.relu(x)
        x = self.output_projection(x)
        return x
