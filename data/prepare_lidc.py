"""Prepare publicly sourced LIDC CT/radiograph pairs without packaging images."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

from data.preprocessing import (
    LUNG_LOBES, body_crop, canonical_ct, dicom_characteristics, load_radiograph,
    percentile_normalize, target_affine, voxel_grid,
)


def select_pair(case: Path, *, min_ct_slices: int) -> tuple[Path, Path] | None:
    series = {}
    for path in sorted(case.rglob("*.dcm")):
        series.setdefault(path.parent, []).append(path)
    ct, dx = [], []
    for files in series.values():
        header = pydicom.dcmread(files[0], force=True, stop_before_pixels=True,
                                specific_tags=["Modality", "Rows", "Columns"])
        size = int(header.get("Rows", 0)), int(header.get("Columns", 0))
        if header.get("Modality") == "CT" and len(files) >= min_ct_slices:
            ct.append(((len(files), *size), files[0].parent))
        elif header.get("Modality") in {"DX", "CR"}:
            dx.append(((size[0] * size[1], len(files)), files[0]))
    if not ct or not dx:
        return None
    return max(ct, key=lambda pair: pair[0])[1], max(dx, key=lambda pair: pair[0])[1]


def convert_series(directory: Path, output: Path) -> None:
    candidates = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(directory))
    if not candidates:
        raise ValueError(f"No readable CT series in {directory}")
    files = max((sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(directory), series) for series in candidates),
                key=len)
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    sitk.WriteImage(reader.Execute(), str(output))


def prepare_pair(ct_path: Path, segmentation: Path, radiograph: Path, output: Path) -> None:
    ct, affine = canonical_ct(ct_path)
    crop = body_crop(ct)
    cropped = ct[crop]
    lobes = {}
    metadata = []
    full_union = np.zeros(cropped.shape, dtype=bool)
    for label in LUNG_LOBES:
        lobe, lobe_affine = canonical_ct(segmentation / f"{label}.nii.gz")
        if lobe.shape != ct.shape or not np.allclose(affine, lobe_affine):
            raise ValueError(f"CT and lung annotation do not share a grid for {label}")
        if not np.any(lobe > 0.5):
            continue
        mask = lobe[crop] > 0.5
        full_union |= mask
        resampled = voxel_grid(mask)
        lobes[label] = resampled
        metadata.append({"name": label, "voxel_occupancy": int(resampled.sum())})
    if not full_union.any():
        raise ValueError(f"No nonempty lung target from {segmentation}")
    lobes["lung_union"] = voxel_grid(full_union)
    np.savez_compressed(output / "voxels3d.npz", **lobes)
    np.save(output / "xray.npy", percentile_normalize(load_radiograph(radiograph)))
    (output / "meta.json").write_text(json.dumps({
        **dicom_characteristics(radiograph), "labels": metadata,
        "lung_union_voxels_grid": int(lobes["lung_union"].sum()),
        "target_affine": target_affine(crop, cropped.shape, affine).tolist(),
    }, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="TCIA LIDC-IDRI patient directories")
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--device", default="gpu", help="TotalSegmentator device")
    parser.add_argument("--min-ct-slices", type=int, default=20)
    args = parser.parse_args()
    patients = sorted(args.src.glob("LIDC-IDRI-*"))
    if not patients:
        parser.error("No LIDC-IDRI patient directories found")
    args.dst.mkdir(parents=True, exist_ok=False)
    prepared = []
    for patient in patients:
        selected = select_pair(patient, min_ct_slices=args.min_ct_slices)
        if selected is None:
            print(f"{patient.name}: no eligible CT/radiograph pair")
            continue
        directory, radiograph = selected
        output = args.dst / patient.name
        output.mkdir()
        ct_path = output / "ct.nii.gz"
        masks = output / "segmentations"
        convert_series(directory, ct_path)
        subprocess.run(["TotalSegmentator", "-i", str(ct_path), "-o", str(masks), "-ta", "total",
                        "-rs", *LUNG_LOBES, "-ot", "nifti", "-d", args.device], check=True)
        prepare_pair(ct_path, masks, radiograph, output)
        prepared.append(patient.name)
        print(f"Wrote {patient.name}", flush=True)
    if not prepared:
        raise ValueError("No complete CT/radiograph pairs")
    (args.dst / "manifest.json").write_text(json.dumps({"cases": prepared}, indent=2) + "\n")


if __name__ == "__main__":
    main()
