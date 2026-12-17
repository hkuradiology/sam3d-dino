"""Generate ChestX-Det PSPNet 2D lung masks for native-grid workflows."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.datasets import make_splits
from data.preprocessing import PREDICTED_LUNG_KEY, load_radiograph, percentile_normalize


class LungSegmenter:
    def __init__(self, device: torch.device):
        import torchxrayvision as xrv

        self.device = device
        self.model = xrv.baseline_models.chestx_det.PSPNet().to(device).eval()
        self.indices = [self.model.targets.index(name) for name in ("Left Lung", "Right Lung")]

    @torch.inference_mode()
    def __call__(self, image: np.ndarray) -> np.ndarray:
        from torchxrayvision.datasets import normalize

        h, w = image.shape
        side = max(h, w)
        top, left = (side - h) // 2, (side - w) // 2
        padded = np.full((side, side), image.min(), dtype=np.float32)
        padded[top:top + h, left:left + w] = image
        array = normalize(percentile_normalize(padded) * 255, 255)
        logits = self.model(torch.from_numpy(array.astype(np.float32))[None, None].to(self.device))
        if isinstance(logits, dict):
            logits = logits["out"] if "out" in logits else logits["logits"]
        probability = logits[:, self.indices].sigmoid().amax(dim=1, keepdim=True)
        if probability.shape[-2:] != (side, side):
            probability = F.interpolate(probability, size=(side, side), mode="bilinear", align_corners=False)
        return (probability[0, 0, top:top + h, left:left + w].cpu().numpy() >= 0.5).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("totalseg", "lidc"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    _, splits = make_splits(args.root, args.source)
    segment = LungSegmenter(torch.device(args.device))
    for cases in splits.values():
        for case in cases:
            mask = segment(load_radiograph(case.image_path))
            destination = args.out / case.case_id / "mask2d.npz"
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(destination, **{PREDICTED_LUNG_KEY: mask})
            print(f"Wrote {case.case_id}", flush=True)


if __name__ == "__main__":
    main()
