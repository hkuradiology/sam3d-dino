"""Deterministic split followed by case-level CT-lung-target eligibility."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from data.preprocessing import LUNG_LOBES, load_binary_target

RESERVED = Path(__file__).parent / "splits" / "totalseg_reserved.json"
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Case:
    source: str
    case_id: str
    folder: Path
    meta: dict
    lobes: tuple[str, ...]

    @property
    def image_path(self) -> Path:
        return self.folder / ("drr_ap.npy" if self.source == "totalseg" else "xray.npy")

    def target(self, *, training: bool = False, published_evaluation: bool = False) -> np.ndarray:
        path = self.folder / "voxels3d.npz"
        keys = self.lobes
        if training and self.source == "lidc":
            with np.load(path, allow_pickle=False) as archive:
                if "lung_union" in archive:
                    keys = ("lung_union",)
        if published_evaluation and self.source == "totalseg":
            with np.load(path, allow_pickle=False) as archive:
                keys = tuple(key for key in LUNG_LOBES if key in archive)
        return load_binary_target(path, keys)


def make_splits(root: Path, source: str) -> tuple[dict[str, list[str]], dict[str, list[Case]]]:
    if source not in {"totalseg", "lidc"}:
        raise ValueError(f"Unknown cohort: {source}")
    ids = json.loads((root / "manifest.json").read_text())["cases"]
    if (len(ids) != len(set(ids)) or len(ids) < 3 or
            any(Path(case_id).name != case_id or case_id in {"", ".", ".."} for case_id in ids)):
        raise ValueError(f"Invalid or duplicate case IDs: {root / 'manifest.json'}")
    reserved = set(json.loads(RESERVED.read_text())["reserved_case_ids"]) if source == "totalseg" else set()
    cases = sorted(set(ids) - reserved)
    perm = np.random.default_rng(0).permutation(len(cases))
    n_val = max(1, round(0.1 * len(cases)))
    n_test = max(1, round((0.3 if source == "lidc" else 0.1) * len(cases)))
    assigned = {
        "train": sorted(cases[i] for i in perm[n_test + n_val:]),
        "val": sorted(cases[i] for i in perm[n_test:n_test + n_val]),
        "test": sorted(cases[i] for i in perm[:n_test]),
    }
    retained: dict[str, list[Case]] = {}
    for split, split_ids in assigned.items():
        retained[split] = []
        for case_id in split_ids:
            folder = root / case_id
            meta = json.loads((folder / "meta.json").read_text())
            lobes = tuple(label["name"] for label in meta["labels"] if label["name"] in LUNG_LOBES
                          and (source == "lidc" or label["voxel_occupancy"] >= 5))
            if source == "totalseg":
                eligible = bool(lobes)
            else:
                eligible = meta["lung_union_voxels_grid"] >= 5
                if eligible and not lobes:
                    raise ValueError(f"Eligible case is missing its five-lobe target metadata: {folder}")
            if eligible:
                retained[split].append(Case(source, case_id, folder, meta, lobes))
    return assigned, retained


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("totalseg", "lidc"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, help="Local output containing assigned and retained case IDs")
    args = parser.parse_args()
    assigned, retained = make_splits(args.root, args.source)
    for split in SPLITS:
        print(f"{split}: {len(assigned[split])} assigned, {len(retained[split])} retained")
    if args.out:
        args.out.write_text(json.dumps({
            "assigned": assigned, "retained": {k: [c.case_id for c in v] for k, v in retained.items()},
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
