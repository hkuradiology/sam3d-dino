"""Radiograph, CT-grid, and DICOM preprocessing shared by release workflows."""

import re
from pathlib import Path

import numpy as np
from PIL import Image

LUNG_LOBES = (
    "lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
    "lung_middle_lobe_right", "lung_lower_lobe_right",
)
PREDICTED_LUNG_KEY = "lung"


def percentile_normalize(image: np.ndarray, *, training: bool = False) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2 or not image.size or not np.isfinite(image).all():
        raise ValueError("Expected a nonempty finite grayscale image")
    low, high = np.percentile(image, (1, 99))
    denominator = high - low
    if training:
        denominator += 1e-8
    if denominator == 0:
        return np.zeros_like(image)
    return np.clip((image - low) / denominator, 0, 1).astype(np.float32)


def resize_normalized(image: np.ndarray, *, mask: bool = False) -> np.ndarray:
    if image.shape == (384, 384):
        return image.astype(np.float32, copy=False)
    source = Image.fromarray((image * 255).round().astype(np.uint8))
    method = Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR
    return np.asarray(source.resize((384, 384), method), dtype=np.float32) / 255.0


def load_radiograph(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False).astype(np.float32)
    if path.suffix.lower() == ".dcm":
        import pydicom

        dataset = pydicom.dcmread(path, force=True)
        array = dataset.pixel_array.astype(np.float32)
        array = array * float(dataset.get("RescaleSlope", 1)) + float(dataset.get("RescaleIntercept", 0))
        if str(dataset.get("PhotometricInterpretation", "")).upper() == "MONOCHROME1":
            array = array.max() - array
        return array
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32)


def dicom_characteristics(path: Path) -> dict:
    import pydicom

    header = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=[
        "ViewPosition", "PatientOrientation", "PatientAge", "PatientSex", "Modality",
    ])
    position = str(header.get("ViewPosition", "")).strip().upper()
    view = {"AP": "frontal", "PA": "frontal", "LAT": "lateral", "LL": "lateral", "RL": "lateral"}.get(position)
    directions = set(header.get("PatientOrientation", []))
    orientation = None
    if directions & {"H", "F"}:
        if directions & {"L", "R"}:
            orientation = "frontal"
        elif directions & {"A", "P"}:
            orientation = "lateral"
    plane = "conflicting" if view and orientation and view != orientation else view or orientation or "unknown"
    age = re.fullmatch(r"(\d{3})([YMWD])", str(header.get("PatientAge", "")))
    divisor = {"Y": 1, "M": 12, "W": 52, "D": 365}
    sex = str(header.get("PatientSex", "")).upper()
    return {
        "plane": plane,
        "age": int(age[1]) / divisor[age[2]] if age else None,
        "sex": sex if sex in {"F", "M"} else None,
        "modality": str(header.get("Modality", "")),
    }


def canonical_ct(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import nibabel as nib

    image = nib.as_closest_canonical(nib.load(path))
    return np.asarray(image.dataobj, dtype=np.float32), image.affine


def canonical_spacing(path: Path) -> np.ndarray:
    import nibabel as nib

    image = nib.as_closest_canonical(nib.load(path))
    return np.asarray(image.header.get_zooms()[:3], dtype=float)


def synthetic_shape_affine(shape: tuple[int, ...], spacing: np.ndarray) -> np.ndarray:
    """Canonical RAS aspect, without a patient-space pose claim."""
    return np.diag([*((np.asarray(shape) - 1) / 63 * spacing), 1.0])


def body_crop(ct: np.ndarray) -> tuple[slice, ...]:
    coordinates = np.nonzero(ct > -500)
    if not coordinates[0].size:
        return (slice(None),) * 3
    return tuple(
        slice(max(0, int(axis.min()) - 4), min(size, int(axis.max()) + 5))
        for axis, size in zip(coordinates, ct.shape)
    )


def voxel_grid(mask: np.ndarray) -> np.ndarray:
    from scipy.ndimage import zoom

    return (zoom(mask.astype(np.float32), [64 / size for size in mask.shape],
                 order=1, mode="nearest") > 0.5).astype(np.uint8)


def target_affine(crop: tuple[slice, ...], shape: tuple[int, ...], affine: np.ndarray) -> np.ndarray:
    # scipy.ndimage.zoom(grid_mode=False) aligns the first and last voxel centers.
    transform = np.eye(4)
    transform[:3, :3] = np.diag((np.asarray(shape) - 1) / 63)
    transform[:3, 3] = [axis.start or 0 for axis in crop]
    return affine @ transform


def load_binary_target(path: Path, keys: tuple[str, ...]) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        if not keys:
            raise ValueError(f"No target lobe keys specified: {path}")
        masks = []
        for key in keys:
            mask = archive[key]
            if mask.shape != (64, 64, 64) or not np.isfinite(mask).all():
                raise ValueError(f"Bad target grid for {key} in {path}")
            masks.append(mask > 0.5)
        return np.logical_or.reduce(masks)
