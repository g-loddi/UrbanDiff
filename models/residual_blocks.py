import torch
import torch.nn as nn


def Conv3d(*args, **kwargs):
    layer = nn.Conv3d(*args, **kwargs)
    nn.init.kaiming_normal_(layer.weight)
    return layer


def Conv2d(*args, **kwargs):
    layer = nn.Conv2d(*args, **kwargs)
    nn.init.kaiming_normal_(layer.weight)
    return layer


@torch.jit.script
def silu(x):
    return x * torch.sigmoid(x)


_BRANCH_STATS_EPS = 1e-12


def _stat_float(tensor):
    return float(tensor.detach().cpu().item())


def _rms(tensor):
    x = tensor.detach().float()
    return _stat_float(torch.sqrt(torch.mean(x * x)))


def append_glu_branch_stats(row, branch_name, gate, activation):
    with torch.no_grad():
        gate_sigmoid = torch.sigmoid(gate.detach()).float()
        row[f"gate_{branch_name}_mean"] = _stat_float(gate_sigmoid.mean())
        row[f"gate_{branch_name}_std"] = _stat_float(gate_sigmoid.std(unbiased=False))
        row[f"gate_{branch_name}_low_frac"] = _stat_float((gate_sigmoid < 0.1).float().mean())
        row[f"gate_{branch_name}_high_frac"] = _stat_float((gate_sigmoid > 0.9).float().mean())
        row[f"act_{branch_name}_rms"] = _rms(activation)


def append_activation_ratios(row, branch_names):
    if len(branch_names) <= 1:
        return
    total = sum(float(row.get(f"act_{name}_rms", 0.0)) for name in branch_names) + _BRANCH_STATS_EPS
    for name in branch_names:
        row[f"act_{name}_ratio"] = float(row.get(f"act_{name}_rms", 0.0)) / total


def append_output_projection_weight_stats(row, output_projection, branches):
    with torch.no_grad():
        weight = output_projection.weight.detach().float()
        out_mid = int(output_projection.out_channels) // 2
        output_groups = (("res", 0, out_mid), ("skip", out_mid, int(output_projection.out_channels)))
        for output_name, output_start, output_end in output_groups:
            norms = {}
            for branch_name, input_start, input_end in branches:
                norm = torch.linalg.vector_norm(weight[output_start:output_end, input_start:input_end])
                value = _stat_float(norm)
                row[f"w_{output_name}_from_{branch_name}_norm"] = value
                norms[branch_name] = value
            if len(branches) > 1:
                total = sum(norms.values()) + _BRANCH_STATS_EPS
                for branch_name, value in norms.items():
                    row[f"w_{output_name}_{branch_name}_ratio"] = value / total


class BidirectionalConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, dilation):
        super().__init__()
        self.conv_forward = Conv3d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.conv_reverse = Conv3d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)

    def forward(self, x):
        forward_out = self.conv_forward(x)
        reversed_x = x.flip(dims=[2])
        reverse_out = self.conv_reverse(reversed_x)
        reverse_out = reverse_out.flip(dims=[2])
        return forward_out + reverse_out
