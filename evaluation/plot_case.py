"""Render a comparison row from user-supplied radiograph and volume arrays."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage.measure import marching_cubes

from data.preprocessing import load_radiograph, percentile_normalize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("inference", type=Path, help=".npz produced by inference.py")
    parser.add_argument("--volume", nargs=2, action="append", metavar=("LABEL", "BINARY_NPY"),
                        required=True, help="Repeat in panel order; supply already normalized masks if appropriate")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    figure = plt.figure(figsize=(2.3 * (len(args.volume) + 2), 3), layout="constrained")
    with np.load(args.inference, allow_pickle=False) as archive:
        for index, (title, array) in enumerate((
            ("Radiograph", percentile_normalize(load_radiograph(args.image))), ("2D mask", archive["mask2d"]),
        ), start=1):
            ax = figure.add_subplot(1, len(args.volume) + 2, index)
            ax.imshow(array, cmap="gray")
            ax.set_title(title)
            ax.axis("off")
    for index, (label, path) in enumerate(args.volume, start=3):
        mask = np.load(path, allow_pickle=False)
        if mask.ndim != 3 or not np.isin(mask, [False, True]).all():
            raise ValueError(f"{path} must contain a binary 3D array")
        ax = figure.add_subplot(1, len(args.volume) + 2, index, projection="3d")
        if mask.any():
            points, faces, *_ = marching_cubes(np.pad(mask, 1), level=0.5)
            ax.plot_trisurf(*points.T, triangles=faces, color="#659ec1", linewidth=0)
        else:
            ax.text2D(0.35, 0.5, "Empty mask", transform=ax.transAxes)
        ax.set(xlim=(0, mask.shape[0] + 1), ylim=(0, mask.shape[1] + 1), zlim=(0, mask.shape[2] + 1))
        ax.set_box_aspect(mask.shape)
        ax.view_init(elev=10, azim=90)
        ax.set_title(label)
        ax.axis("off")
    figure.savefig(args.out, dpi=200)
    plt.close(figure)


if __name__ == "__main__":
    main()
