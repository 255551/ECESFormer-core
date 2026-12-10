"""Evaluate a checkpoint against local binary text-line masks."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from infer import DEFAULT_CONFIG, build_model, predict_mask, read_image

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def files_by_stem(directory, suffixes):
    files = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in suffixes:
            if path.stem in files:
                raise ValueError(f"Duplicate filename stem in {directory}: {path.stem}")
            files[path.stem] = path
    return files


def read_truth(path):
    with Image.open(path) as image:
        if image.mode not in {"1", "L", "P"}:
            raise ValueError(f"Expected a single-channel mask: {path}")
        labels = np.asarray(image)
    values = set(np.unique(labels))
    if not (values <= {0, 1} or values <= {0, 255}):
        raise ValueError(f"Expected mask values 0/1 or 0/255: {path}")
    return labels != 0


def evaluate(model, images, masks):
    totals = dict(tp=0, tn=0, fp=0, fn=0)
    for stem, path in images.items():
        truth = read_truth(masks[stem])
        image = read_image(path)
        if truth.shape != image.shape[:2]:
            raise ValueError(f"Image and mask dimensions differ for {stem}")
        prediction = predict_mask(model, image) == 1
        totals["tp"] += int(np.count_nonzero(prediction & truth))
        totals["tn"] += int(np.count_nonzero(~prediction & ~truth))
        totals["fp"] += int(np.count_nonzero(prediction & ~truth))
        totals["fn"] += int(np.count_nonzero(~prediction & truth))

    tp, tn, fp, fn = (totals[key] for key in ("tp", "tn", "fp", "fn"))

    def percent(numerator, denominator):
        return 100 * numerator / denominator if denominator else None

    return {
        "samples": len(images),
        "pixel_counts": totals,
        "foreground_iou_pct": percent(tp, tp + fp + fn),
        "dice_pct": percent(2 * tp, 2 * tp + fp + fn),
        "pixel_accuracy_pct": percent(tp + tn, tp + tn + fp + fn),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    images = files_by_stem(args.images, IMAGE_TYPES)
    masks = files_by_stem(args.masks, {".png"})
    if not images:
        parser.error("No input images found")
    if images.keys() != masks.keys():
        missing = sorted(images.keys() - masks.keys())[:5]
        extra = sorted(masks.keys() - images.keys())[:5]
        parser.error(f"Image/mask filenames differ. Missing masks: {missing}. Extra masks: {extra}.")
    if args.output.suffix.lower() != ".json":
        parser.error("--output must end in .json")

    model = build_model(args.config, args.device, args.checkpoint)
    result = evaluate(model, images, masks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
