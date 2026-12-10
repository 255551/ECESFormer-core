"""Run a CPU forward pass through the four reusable modules."""

import torch
import torch.nn.functional as F

from ecesformer_core import BidirectionalMixer, CGAFusion, EGA, MultiScaleEnhancement, laplace


def main():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    image = torch.rand(1, 3, 64, 64)
    features = torch.rand(1, 64, 16, 16)
    window = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0])
    gaussian = (torch.outer(window, window) / 256).view(1, 1, 5, 5)

    with torch.inference_mode():
        edges = laplace(image.mean(dim=1, keepdim=True), gaussian)
        edges = F.interpolate(edges, size=features.shape[-2:], mode="bilinear", align_corners=True)
        attended = EGA(64).eval()(features, edges, gaussian)
        tokens = attended.flatten(2).transpose(1, 2)
        mixed = BidirectionalMixer(64, kernel_size=7, init_scale=0.0).eval()(tokens)

        shallow = torch.rand(1, 256, 16, 16)
        adjacent = torch.rand(1, 256, 16, 16)
        enhanced = MultiScaleEnhancement(256, scales=(1, 2, 4)).eval()(shallow)
        fused = CGAFusion(256).eval()(enhanced, adjacent)

    assert attended.shape == features.shape
    assert mixed.shape == tokens.shape
    assert enhanced.shape == fused.shape == shallow.shape
    for name, output in (("EGA", attended), ("BiMamba", mixed), ("MSE", enhanced), ("CGA", fused)):
        if not torch.isfinite(output).all():
            raise ValueError(f"{name} produced non-finite values")
        print(f"{name}: {tuple(output.shape)}")


if __name__ == "__main__":
    main()
