"""Score normalized shapes from saved native-grid or GAN model-local masks."""

import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np

from data.datasets import Case, make_splits
from data.generate_drr import ap_projection
from data.preprocessing import body_crop, canonical_ct, canonical_spacing, synthetic_shape_affine, target_affine, voxel_grid
from evaluate import characteristics
from evaluation.metrics import binary_dice
from evaluation.normalization import normalize_shape


def reference_affine(case: Case, raw_root: Path | None) -> np.ndarray:
    if "target_affine" in case.meta:
        return np.asarray(case.meta["target_affine"])
    if case.source == "lidc":
        image = nib.as_closest_canonical(nib.load(case.meta["ct_nifti_path"]))
        crop = tuple(slice(*axis) for axis in case.meta["crop_slices"])
        shape = tuple(len(range(*axis.indices(n))) for axis, n in zip(crop, image.shape))
        return target_affine(crop, shape, image.affine)
    if raw_root is None:
        raise ValueError("--raw-totalseg is required when the target affine is absent")
    case_dir = raw_root / case.case_id
    ct_path = case_dir / "ct.nii.gz"
    ct, _ = canonical_ct(ct_path)
    spacing = canonical_spacing(ct_path)
    crop = body_crop(ct)
    image = np.load(case.image_path, allow_pickle=False)
    replay = ap_projection(ct[crop], float(spacing[1]), image.shape)
    if not np.array_equal(replay, image):
        raise ValueError(f"Regenerated DRR differs from the input for {case.case_id}")
    with np.load(case.folder / "voxels3d.npz", allow_pickle=False) as archive:
        for label in case.lobes:
            path = case_dir / "segmentations" / f"{label}.nii.gz"
            original, _ = canonical_ct(path)
            if not np.array_equal(voxel_grid(original[crop] > 0.5), archive[label]):
                raise ValueError(f"Regenerated target differs for {case.case_id}: {label}")
    return synthetic_shape_affine(ct[crop].shape, spacing)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("totalseg", "lidc"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--raw-totalseg", type=Path)
    parser.add_argument("--gan", action="store_true", help="Read each GAN's model-local lung_union.nii.gz")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    _, splits = make_splits(args.root, args.source)
    rows = []
    for case in splits["test"]:
        affine = reference_affine(case, args.raw_totalseg)
        reference = normalize_shape(case.target(published_evaluation=True), affine)
        if args.gan:
            image = nib.load(args.predictions / case.case_id / "lung_union.nii.gz")
            prediction = normalize_shape(np.asarray(image.dataobj), image.affine)
        else:
            with np.load(args.predictions / f"{case.case_id}.npz", allow_pickle=False) as archive:
                prediction = normalize_shape(archive["mask"], affine)
        rows.append({"source": case.source, "case_id": case.case_id, "dice": binary_dice(prediction, reference, epsilon=0),
                     **characteristics(case)})
    if not rows:
        raise ValueError("Empty held-out cohort")
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
