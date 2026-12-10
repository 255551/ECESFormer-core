"""PyTorch core modules from the archived ECESFormer reconstruction."""

import torch
from torch import nn
from torch.nn import functional as F

def laplace(image, kernel):
    # Reflection padding needs an axis longer than the Gaussian padding.
    padding_mode = "reflect" if min(image.shape[-2:]) > 2 else "replicate"
    low = F.conv2d(F.pad(image, (2, 2, 2, 2), mode=padding_mode), kernel)
    low = low[:, :, ::2, ::2]
    up = torch.stack((low, torch.zeros_like(low)), dim=-1).flatten(-2)
    up = torch.stack((up, torch.zeros_like(up)), dim=-2).flatten(-3, -2)
    smooth = F.conv2d(F.pad(up, (2, 2, 2, 2), mode=padding_mode), 4 * kernel)
    return image - smooth[:, :, :image.shape[2], :image.shape[3]]


class ChannelGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Flatten(), nn.Linear(channels, channels // 16),
            nn.ReLU(), nn.Linear(channels // 16, channels),
        )

    def forward(self, x):
        response = self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1))
        return x * torch.sigmoid(response)[:, :, None, None]


class SpatialGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x):
        pooled = torch.cat((x.max(1, keepdim=True).values, x.mean(1, keepdim=True)), dim=1)
        return x * torch.sigmoid(self.spatial(pooled))


class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ChannelGate = ChannelGate(channels)
        self.SpatialGate = SpatialGate()

    def forward(self, x):
        return self.SpatialGate(self.ChannelGate(x))


class EGA(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(3 * channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
        )
        self.attention = nn.Sequential(
            nn.Conv2d(channels, 1, 3, padding=1), nn.BatchNorm2d(1), nn.Sigmoid(),
        )
        self.cbam = CBAM(channels)

    def forward(self, x, input_edges, kernel):
        probability = torch.sigmoid(x.mean(dim=1, keepdim=True))
        boundary = laplace(probability, kernel)
        merged = self.fusion_conv(torch.cat(
            (x * (1 - probability), x * boundary, x * input_edges), dim=1,
        ))
        return self.cbam(x + merged * self.attention(merged))


class BidirectionalMixer(nn.Module):
    def __init__(self, channels, kernel_size, init_scale):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.in_proj = nn.Linear(channels, 2 * channels)
        self.dw_conv = nn.Conv1d(channels, channels, kernel_size, groups=channels)
        self.rev_dw_conv = nn.Conv1d(channels, channels, kernel_size, groups=channels)
        self.out_proj = nn.Linear(channels, channels)
        self.res_scale = nn.Parameter(torch.tensor([init_scale]))
        self.left_padding = kernel_size - 1

    def forward(self, x):
        values, gate = self.in_proj(self.norm(x)).chunk(2, dim=-1)
        values = values.transpose(1, 2)
        forward = self.dw_conv(F.pad(values, (self.left_padding, 0)))
        reverse = self.rev_dw_conv(F.pad(values.flip((-1,)), (self.left_padding, 0))).flip((-1,))
        mixed = (F.silu(forward) + F.silu(reverse)).transpose(1, 2) * 0.5
        return x + self.res_scale * self.out_proj(mixed * F.silu(gate))


class MultiScaleEnhancement(nn.Module):
    def __init__(self, channels, scales):
        super().__init__()
        merged_channels = channels * len(scales)
        self.convs = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=scale, dilation=scale,
                          groups=channels // 4, bias=False),
                nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
            )
            for scale in scales
        )
        self.weight_generator = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(merged_channels, len(scales), 1), nn.Softmax(1),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(merged_channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
        )
        self.residual_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, 1, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        branches = [conv(x) for conv in self.convs]
        merged = torch.cat(branches, dim=1)
        weights = self.weight_generator(merged).split(1, dim=1)
        enhanced = sum(branch * weight for branch, weight in zip(branches, weights))
        gate = self.residual_gate(enhanced)
        return self.fusion(merged) + gate * enhanced + (1 - gate) * x


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa = nn.Conv2d(2, 1, 7, padding=3, padding_mode="reflect")

    def forward(self, x):
        pooled = torch.cat((x.mean(1, keepdim=True), x.max(1, keepdim=True).values), dim=1)
        return torch.sigmoid(self.sa(pooled))


class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ca = nn.Sequential(
            nn.Conv2d(channels, channels // 8, 1), nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, channels, 1),
        )

    def forward(self, x):
        return torch.sigmoid(self.ca(F.adaptive_avg_pool2d(x, 1)))


class PixelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.pa2 = nn.Conv2d(2 * channels, channels, 7, padding=3,
                             padding_mode="reflect", groups=channels)

    def forward(self, x, attention):
        # Pair each feature channel with its own attention channel before grouping.
        pairs = torch.stack((x, attention), dim=2).flatten(1, 2)
        return torch.sigmoid(self.pa2(pairs))


class CGAFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.sa = SpatialAttention()
        self.ca = ChannelAttention(channels)
        self.pa = PixelAttention(channels)
        self.conv = nn.Conv2d(channels, channels, 1)

    def forward(self, x, y):
        initial = x + y
        attention = self.pa(initial, self.sa(initial) + self.ca(initial))
        return self.conv(initial + attention * x + (1 - attention) * y)
