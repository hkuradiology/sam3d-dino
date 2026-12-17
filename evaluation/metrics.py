"""Native-grid Dice (epsilon 1) and normalized-shape Dice (unsmoothed)."""

import numpy as np


def binary_dice(prediction: np.ndarray, reference: np.ndarray, *, epsilon: float = 1.0) -> float:
    if prediction.shape != reference.shape or prediction.ndim != 3:
        raise ValueError("Dice requires equally shaped three-dimensional masks")
    if not all(np.isin(mask, [0, 1]).all() for mask in (prediction, reference)):
        raise ValueError("Dice requires binary inputs")
    total = int(np.count_nonzero(prediction)) + int(np.count_nonzero(reference))
    if total == 0:
        raise ValueError("Two empty masks do not define a lung Dice score")
    overlap = np.count_nonzero(np.logical_and(prediction, reference))
    return float((2 * overlap + epsilon) / (total + epsilon))
