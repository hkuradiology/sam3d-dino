"""Predict native-grid lung occupancy from one grayscale radiograph."""

import argparse
from pathlib import Path

import numpy as np
import torch

from data.generate_masks import LungSegmenter
from data.preprocessing import load_radiograph, percentile_normalize
from models.checkpoints import load_head
from models.sam3d_dino import XRayToVoxelDino

ENCODERS = ("meddinov3", "dinov3", "dinov2")


def build_model(
    encoder: str, checkpoint: Path, decoder: Path | None, device: torch.device,
) -> torch.nn.Module:
    if encoder == "xraywizard":
        from baselines.xraywizard import XRayWizard
        from pathlib import PosixPath

        model = XRayWizard()
        with torch.serialization.safe_globals([PosixPath]):
            state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        model.load_state_dict(state.get("model", state))
    else:
        if decoder is None:
            raise ValueError("--decoder is required for SAM3D-DINO")
        model = XRayToVoxelDino(ss_decoder_ckpt=decoder, backend=encoder)
        load_head(model, checkpoint)
    return model.to(device).eval()


@torch.inference_mode()
def reconstruct(
    model: torch.nn.Module, image: np.ndarray, mask: np.ndarray | None, device: torch.device,
) -> np.ndarray:
    image = percentile_normalize(image)
    xray = torch.from_numpy(image)[None, None].to(device)
    if mask is None:
        logits = model(xray)
    else:
        if mask.shape != image.shape:
            raise ValueError("The mask must be on the input radiograph grid")
        mask = (mask > 0.5).astype(np.float32)
        logits = model(xray, torch.from_numpy(mask)[None, None].to(device))
    return logits[0, 0].float().sigmoid().cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Grayscale PNG, .npy, or radiograph .dcm")
    parser.add_argument("--encoder", choices=ENCODERS, default="meddinov3")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    model = build_model(args.encoder, args.checkpoint, args.decoder, device)
    image = load_radiograph(args.image)
    if args.image.suffix.lower() == ".dcm":
        image = percentile_normalize(image)
    mask = LungSegmenter(device)(image)
    probability = reconstruct(model, image, mask, device)
    np.savez_compressed(args.out, probability=probability, mask=probability > 0.5, mask2d=mask)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
