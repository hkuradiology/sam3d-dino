"""Independently center and uniformly scale lung shapes in anatomical axes."""

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform


def normalize_shape(mask: np.ndarray, affine: np.ndarray) -> np.ndarray:
    if mask.ndim != 3 or not np.isin(mask, [False, True]).all():
        raise ValueError("Expected a binary 3D mask")
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("Expected a finite 4x4 source-grid affine")
    orientation = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(affine), nib.orientations.axcodes2ornt(("R", "A", "S")),
    )
    ras_to_source = nib.orientations.inv_ornt_aff(orientation, mask.shape)
    axes = (affine @ ras_to_source)[:3, :3]
    spacing = np.linalg.norm(axes, axis=0)
    if not np.allclose(axes / spacing, np.eye(3), atol=1e-5):
        raise ValueError("Oblique and sheared grids require a documented anatomical resampling")
    if not mask.any():
        return np.zeros((128, 128, 128), dtype=bool)
    coordinates = np.nonzero(nib.orientations.apply_orientation(mask, orientation))
    low, high = (np.array([reduce(axis) for axis in coordinates]) for reduce in (np.min, np.max))
    scale = 120.0 / np.max((high - low + 1) * spacing)
    ras_to_normalized = np.eye(4)
    ras_to_normalized[:3, :3] = np.diag(spacing * scale)
    ras_to_normalized[:3, 3] = 63.5 - spacing * scale * (low + high) / 2
    normalized_to_source = np.linalg.inv(ras_to_normalized @ np.linalg.inv(ras_to_source))
    return affine_transform(
        mask.astype(np.uint8), normalized_to_source[:3, :3], offset=normalized_to_source[:3, 3],
        output_shape=(128, 128, 128), order=0, mode="grid-constant", cval=0, prefilter=False,
    ).astype(bool)
