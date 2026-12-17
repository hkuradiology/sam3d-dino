"""Evaluate one prepared test cohort on the native reference grid."""

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from data.datasets import Case, make_splits
from data.generate_masks import LungSegmenter
from data.preprocessing import dicom_characteristics, load_radiograph
from evaluation.metrics import binary_dice
from inference import ENCODERS, build_model, reconstruct

TS_COVERAGE = Path(__file__).parent / "data" / "splits" / "totalseg_test_coverage.json"


def characteristics(case: Case) -> dict:
    if case.source == "totalseg":
        return {"plane": "frontal", "age": "", "sex": ""}
    if "plane" in case.meta:
        return {key: case.meta[key] for key in ("plane", "age", "sex")}
    fields = dicom_characteristics(Path(case.meta["xray_dicom_path"]))
    return {key: fields[key] for key in ("plane", "age", "sex")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("totalseg", "lidc"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--encoder", choices=(*ENCODERS, "xraywizard"), default="meddinov3")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--decoder", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="Local output directory; contains per-case results")
    parser.add_argument("--case-id", help="Run one held-out case instead of the entire cohort")
    parser.add_argument("--save-masks", action="store_true", help="Persist local predictions for shape analysis")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    _, splits = make_splits(args.root, args.source)
    cases = [case for case in splits["test"] if not args.case_id or case.case_id == args.case_id]
    if not cases:
        parser.error("No eligible test cases match the request")
    device = torch.device(args.device)
    model = build_model(args.encoder, args.checkpoint, args.decoder, device)
    segment = None if args.encoder == "xraywizard" else LungSegmenter(device)
    coverage = json.loads(TS_COVERAGE.read_text()) if args.source == "totalseg" else {}
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in cases:
        image = load_radiograph(case.image_path)
        mask2d = segment(image) if segment is not None else None
        probability = reconstruct(model, image, mask2d, device)
        reference = case.target(published_evaluation=True)
        mask = probability > 0.5
        dice = binary_dice(mask, reference)
        rows.append({"source": case.source, "case_id": case.case_id, "dice": dice,
                     **characteristics(case), "full_lungs": coverage.get(case.case_id)})
        if args.save_masks:
            np.savez_compressed(args.out / f"{case.case_id}.npz", probability=probability, mask=mask)
        print(f"{case.case_id} Dice={dice:.6f}", flush=True)

    with (args.out / "per_case.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = {"all": [row["dice"] for row in rows]}
    if args.source == "lidc":
        groups["frontal"] = [row["dice"] for row in rows if row["plane"] == "frontal"]
    else:
        groups["full"] = [row["dice"] for row in rows if row["full_lungs"] is True]
        groups["partial"] = [row["dice"] for row in rows if row["full_lungs"] is False]
    summary = {group: {"n": len(scores), "mean": statistics.mean(scores) if scores else None,
                       "sd": statistics.stdev(scores) if len(scores) >= 2 else None}
               for group, scores in groups.items()}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
