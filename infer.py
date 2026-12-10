"""Verify model assembly or segment one image using a compatible checkpoint."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "ecesformer_mit_b5.py"


def build_model(config_path, device, checkpoint=None, *, test_scale=None):
    from mmengine.config import Config
    from mmseg.apis import init_model

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    config = Config.fromfile(str(config_path))
    if test_scale is not None:
        config.test_pipeline[1].scale = test_scale
    model = init_model(config, checkpoint=None, device=device)
    if checkpoint is not None:
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(weights.get("state_dict", weights), strict=True)
    return model


def read_image(path):
    with Image.open(path) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        return np.asarray(rgb)[:, :, ::-1].copy()  # MMSegmentation expects BGR.


@torch.inference_mode()
def predict_mask(model, image):
    from mmseg.apis import inference_model

    prediction = inference_model(model, image)
    mask = prediction.pred_sem_seg.data.squeeze(0).cpu().numpy()
    if mask.shape != image.shape[:2] or not np.all((mask == 0) | (mask == 1)):
        raise RuntimeError(f"Expected a binary mask covering {image.shape[:2]}, got {mask.shape}")
    return mask


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-test", action="store_true", help="Run the full model on a synthetic image")
    mode.add_argument("--image", type=Path, help="Input image path")
    parser.add_argument("--checkpoint", type=Path, help="A state_dict for the selected architecture")
    parser.add_argument("--output", type=Path, help="Output binary mask (.png)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.image:
        if not args.checkpoint or not args.output:
            parser.error("--image requires --checkpoint and --output")
        if args.output.suffix.lower() != ".png":
            parser.error("--output must end in .png")
        if args.output.resolve() in (args.image.resolve(), args.checkpoint.resolve()):
            parser.error("--output must differ from the input image and checkpoint")
    elif args.checkpoint or args.output:
        parser.error("--checkpoint and --output require --image")
    return args


def main():
    args = parse_args()
    if args.smoke_test:
        torch.manual_seed(0)
        torch.set_num_threads(2)
        image = np.full((43, 87, 3), 255, dtype=np.uint8)
        image[10::9, 7:-7] = 0
        model = build_model(args.config, args.device, test_scale=(96, 96))
    else:
        image = read_image(args.image)
        model = build_model(args.config, args.device, args.checkpoint)

    mask = predict_mask(model, image)
    if args.smoke_test:
        print(f"Four-stage forward pass OK. Mask shape: {mask.shape}. Random initialization.")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask.astype(np.uint8) * 255).save(args.output)
        print(f"Saved {mask.shape[1]} x {mask.shape[0]} mask to {args.output}")


if __name__ == "__main__":
    main()
