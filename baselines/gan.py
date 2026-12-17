"""Run single-view AECT-GAN or X2CT-GAN reconstruction."""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import torch
import yaml
from scipy.ndimage import zoom
from torch.nn import functional as F

from data.datasets import make_splits
from data.preprocessing import LUNG_LOBES, load_radiograph

CONFIG = "3DGAN/experiment/singleview2500/d2_singleview2500.yml"
FINGERPRINTS = {
    "aect": (
        "437feef879ed4059319a5e7513036ec71310bfa8a79fbb7647849d6c39de3265",
        "804964fbface680f6808c295807d70db44eb2c46aa0e8abad930105ff68b0c5b",
    ),
    "x2ct": (
        "2c6b439172fde15d6950cbd71f3a8d4cb48da71168048309c0f5828906826f29",
        "9d9241a5062f511956bcc9c36cae255506b8c40bf221739441a15630d533ed47",
    ),
}
LOCAL_AFFINE = np.array([[0, 0, -2.5, 0], [0, -2.5, 0, 0], [2.5, 0, 0, 0], [0, 0, 0, 1]])


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def generator(repo: Path, weights: Path, family: str) -> tuple[torch.nn.Module, dict]:
    path = repo / CONFIG
    if (sha256(path), sha256(weights)) != FINGERPRINTS[family]:
        raise ValueError("The upstream configuration or checkpoint does not match the evaluated release")
    sys.path.insert(0, str(repo / "3DGAN"))
    from lib.model.nets.factory import define_3DG

    cfg = yaml.safe_load(path.read_text())
    network, dim = cfg["NETWORK"], cfg["D3_GAN"]
    model = define_3DG(
        dim["noise_len"], dim["input_shape"], dim["output_shape"],
        network["input_nc_G"], network["output_nc_G"], network["ngf"],
        network["which_model_netG"], network["n_downsampling"],
        norm=network["norm_G"], use_dropout=not network["no_dropout"], gpu_ids=[],
        n_blocks=network["n_blocks"], encoder_input_shape=dim["encoder_input_shape"],
        encoder_input_nc=dim["encoder_input_nc"], encoder_norm=dim["encoder_norm"],
        encoder_blocks=dim["encoder_blocks"], activation_type=network["activation_type"],
        opt=SimpleNamespace(**cfg["CTGAN"], **dim),
    )
    state = torch.load(weights, map_location="cpu", weights_only=True)["state_dict"]
    if all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return model.eval(), cfg


@torch.inference_mode()
def reconstruct_ct(
    model: torch.nn.Module, image: np.ndarray, cfg: dict, family: str,
    source: str, device: torch.device,
) -> np.ndarray:
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("GAN input must be a finite grayscale image")
    if source == "totalseg":
        if image.min() < 0 or image.max() <= 0:
            raise ValueError("Synthetic projections must be nonnegative line integrals")
        image = (image / image.max() * 255).astype(np.uint8).astype(np.float32)
    else:
        if image.min() < 0 or image.max() > 1:
            raise ValueError("Clinical projections must already be normalized to [0,1]")
        image = image * 255
    array = zoom(image[None], np.array([1, 128, 128], np.float32) / np.array([1, *image.shape], np.float32),
                 order=1, grid_mode=False)[0]
    low, high = cfg["XRAY1_MIN_MAX"]
    mean, std = cfg["XRAY1_MEAN_STD"]
    array = (np.round((array - low) / (high - low), 6) - mean) / std
    xray = torch.from_numpy(array[None, None].copy()).to(device)
    if family == "aect":
        kernel = xray.new_tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])[None, None]
        h = F.conv2d(xray, kernel, padding=1)
        v = F.conv2d(xray, kernel.transpose(2, 3), padding=1)
        output = model([xray, torch.sqrt(h.square() + v.square() + 1e-6)])
    else:
        output = model(xray)
    output = output.permute(0, 1, 3, 2, 4)
    if tuple(output.shape) != (1, 1, 128, 128, 128):
        raise ValueError(f"Unexpected GAN output shape: {output.shape}")
    array = output[0, 0].float().cpu().numpy()
    if not np.isfinite(array).all():
        raise ValueError("GAN produced nonfinite values")
    # Author export inverts the stored 0–2500 window, truncates, then subtracts 1024 HU.
    return ((np.clip(array, 0, 1) * 2500).astype(np.int32) - 1024)[::-1].astype(np.float32)


def segment_ct(ct: Path, output: Path, device: str) -> None:
    lobes = output / "segmentations"
    # Use the full standard-resolution segmentation model.
    subprocess.run(["TotalSegmentator", "-i", str(ct), "-o", str(lobes), "-ta", "total",
                    "-ot", "nifti", "-d", device, "-nr", "1", "-ns", "1", "-ndm"], check=True)
    reference = nib.load(ct)
    stack = []
    for name in LUNG_LOBES:
        image = nib.load(lobes / f"{name}.nii.gz")
        if image.shape != reference.shape or not np.allclose(image.affine, reference.affine):
            raise ValueError(f"TotalSegmentator output does not match model-local CT: {name}")
        stack.append(np.asarray(image.dataobj) > 0)
    mask = np.logical_or.reduce(stack).astype(np.uint8)
    nib.save(nib.Nifti1Image(mask, reference.affine), output / "lung_union.nii.gz")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=tuple(FINGERPRINTS))
    parser.add_argument("source", choices=("totalseg", "lidc"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--segment-device", default="gpu")
    parser.add_argument("--ct-only", action="store_true")
    parser.add_argument("--case-id")
    args = parser.parse_args()
    device = torch.device(args.device)
    _, splits = make_splits(args.root, args.source)
    cases = [case for case in splits["test"] if not args.case_id or case.case_id == args.case_id]
    if not cases:
        parser.error("No eligible test cases match the request")
    model, cfg = generator(args.upstream, args.checkpoint, args.family)
    model.to(device)
    for case in cases:
        folder = args.out / case.case_id
        folder.mkdir(parents=True, exist_ok=False)
        ct = folder / "reconstructed_ct.nii.gz"
        reconstructed = reconstruct_ct(model, load_radiograph(case.image_path), cfg, args.family, args.source, device)
        nib.save(nib.Nifti1Image(reconstructed, LOCAL_AFFINE), ct)
        if not args.ct_only:
            segment_ct(ct, folder, args.segment_device)
        print(f"Wrote {case.case_id}", flush=True)


if __name__ == "__main__":
    main()
