"""MMSegmentation integration for the four-stage ECESFormer extension."""

import torch
from torch import nn
from torch.nn import functional as F

from mmseg.models.backbones.mit import MixVisionTransformer
from mmseg.models.decode_heads.segformer_head import SegformerHead
from mmseg.models.utils import nchw_to_nlc, nlc_to_nchw
from mmseg.registry import MODELS

from ecesformer_core import (
    BidirectionalMixer,
    CGAFusion,
    EGA,
    MultiScaleEnhancement,
    laplace,
)


@MODELS.register_module()
class ECESFormerBackbone(MixVisionTransformer):
    """Apply one EGA and sequence mixer after each MiT stage."""

    def __init__(self, mixer_kernel_size=7, mixer_init_scale=0.0, **kwargs):
        super().__init__(**kwargs)
        widths = [norm.normalized_shape[0] for _, _, norm in self.layers]
        self.edge_attention = nn.ModuleList(EGA(width) for width in widths)
        self.sequence_mixers = nn.ModuleList(
            BidirectionalMixer(width, mixer_kernel_size, mixer_init_scale)
            for width in widths
        )
        window = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0])
        gaussian = (torch.outer(window, window) / 256).reshape(1, 1, 5, 5)
        self.register_buffer("gaussian", gaussian, persistent=False)

    def forward(self, image):
        kernel = self.gaussian.to(dtype=image.dtype)
        edges = laplace(image.mean(dim=1, keepdim=True), kernel)
        features = image
        outputs = []
        for i, (patch, blocks, norm) in enumerate(self.layers):
            tokens, spatial_size = patch(features)
            for block in blocks:
                tokens = block(tokens, spatial_size)
            features = nlc_to_nchw(norm(tokens), spatial_size)
            stage_edges = F.interpolate(edges, size=spatial_size, mode="bilinear", align_corners=True)
            attended = self.edge_attention[i](features, stage_edges, kernel.to(dtype=features.dtype))
            mixed = self.sequence_mixers[i](nchw_to_nlc(attended))
            features = nlc_to_nchw(mixed, spatial_size)
            if i in self.out_indices:
                outputs.append(features)
        return outputs


@MODELS.register_module()
class ECESFormerHead(SegformerHead):
    """Enhance the finest decoder feature and fuse adjacent levels with CGA."""

    def __init__(self, dilations=(1, 2, 4), **kwargs):
        super().__init__(**kwargs)
        self.mse = MultiScaleEnhancement(self.channels, dilations)
        self.cga = nn.ModuleList(
            CGAFusion(self.channels) for _ in range(len(self.convs) - 1)
        )

    def forward(self, inputs):
        projected = [projection(feature) for projection, feature
                     in zip(self.convs, self._transform_inputs(inputs))]
        outputs = [self.mse(projected[0])]
        for attention, feature in zip(self.cga, projected[1:]):
            aligned = F.interpolate(
                feature, size=outputs[0].shape[-2:],
                mode=self.interpolate_mode, align_corners=self.align_corners,
            )
            outputs.append(attention(outputs[-1], aligned))
        return self.cls_seg(self.fusion_conv(torch.cat(outputs, dim=1)))
