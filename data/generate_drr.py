"""Reproduce the canonical AP line-integral projections and 64-cube targets."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom

from data.preprocessing import LUNG_LOBES, body_crop, canonical_ct, canonical_spacing, synthetic_shape_affine, voxel_grid


def ap_projection(ct: np.ndarray, spacing_mm: float, hw: tuple[int, int] = (384, 384)) -> np.ndarray:
    mu = np.clip(0.019 * (1.0 + ct / 1000.0), 0.0, None)
    projection = np.flipud((mu.sum(axis=1) * spacing_mm).T)
    return zoom(projection, [size / old for size, old in zip(hw, projection.shape)], order=1, mode="nearest")


def prepare_case(case: Path, destination: Path) -> None:
    ct_path = case / "ct.nii.gz"
    ct, affine = canonical_ct(ct_path)
    spacing = canonical_spacing(ct_path)
    crop = body_crop(ct)
    cropped = ct[crop]
    np.save(destination / "drr_ap.npy", ap_projection(cropped, float(spacing[1])))
    lobes = {}
    metadata = []
    for label in LUNG_LOBES:
        path = case / "segmentations" / f"{label}.nii.gz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing source lobe annotation: {path}")
        source, source_affine = canonical_ct(path)
        if source.shape != ct.shape or not np.allclose(source_affine, affine):
            raise ValueError(f"{path} does not share the canonical CT grid")
        mask = source[crop] > 0.5
        if not mask.any():
            continue
        resampled = voxel_grid(mask)
        lobes[label] = resampled
        metadata.append({"name": label, "voxel_occupancy": int(resampled.sum())})
    np.savez_compressed(destination / "voxels3d.npz", **lobes)
    (destination / "meta.json").write_text(json.dumps({
        "labels": metadata, "target_affine": synthetic_shape_affine(cropped.shape, spacing).tolist(),
    }, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="Extracted TotalSegmentator v2.0.1")
    parser.add_argument("--dst", type=Path, required=True)
    args = parser.parse_args()
    cases = sorted(case for case in args.src.iterdir() if (case / "ct.nii.gz").is_file())
    if not cases:
        parser.error("No case subdirectories containing ct.nii.gz")
    args.dst.mkdir(parents=True, exist_ok=False)
    for case in cases:
        target = args.dst / case.name
        target.mkdir()
        prepare_case(case, target)
        print(f"Wrote {case.name}", flush=True)
    (args.dst / "manifest.json").write_text(json.dumps({"cases": [case.name for case in cases]}, indent=2) + "\n")


if __name__ == "__main__":
    main()
