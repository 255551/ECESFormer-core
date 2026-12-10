"""Four-stage MiT-B5 configuration for binary text-line segmentation."""

custom_imports = dict(imports=["models.ecesformer"], allow_failed_imports=False)
default_scope = "mmseg"

model = dict(
    type="EncoderDecoder",
    data_preprocessor=dict(
        type="SegDataPreProcessor",
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_val=0,
        test_cfg=dict(size_divisor=32),
    ),
    backbone=dict(
        type="ECESFormerBackbone",
        embed_dims=64,
        num_layers=[3, 6, 40, 3],
        num_heads=[1, 2, 5, 8],
        sr_ratios=[8, 4, 2, 1],
        out_indices=(0, 1, 2, 3),
        drop_path_rate=0.1,
        mixer_kernel_size=7,
        mixer_init_scale=0.0,
    ),
    decode_head=dict(
        type="ECESFormerHead",
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        channels=256,
        num_classes=2,
        dilations=(1, 2, 4),
        dropout_ratio=0.1,
        norm_cfg=dict(type="BN", requires_grad=True),
        align_corners=False,
    ),
    test_cfg=dict(mode="whole"),
)

test_pipeline = [
    dict(type="LoadImageFromNDArray"),
    dict(type="Resize", scale=(512, 512), keep_ratio=True),
    dict(type="PackSegInputs"),
]
