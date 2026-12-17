"""Aggregate matched per-case Dice results into manuscript comparison tables."""

import argparse
import csv
import math
import statistics
from pathlib import Path

NATIVE = (
    "dinov3_joint", "dinov3_synthetic", "meddino_joint", "meddino_synthetic",
    "xraywizard_joint", "xraywizard_synthetic", "dinov2_joint",
)
NORMALIZED = ("meddino_joint", "aect", "x2ct")
COUNTS = {"totalseg": 89, "lidc": 87, "lidc_frontal": 46, "pooled": 176}


def read_scores(path: Path, source: str) -> dict[str, dict]:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {row["case_id"]: row for row in rows}
    if len(result) != len(rows) or len(result) != COUNTS[source]:
        raise ValueError(f"{path}: expected {COUNTS[source]} unique test cases")
    for row in result.values():
        row["dice"] = float(row["dice"])
        if not math.isfinite(row["dice"]) or not 0 <= row["dice"] <= 1:
            raise ValueError(f"{path}: invalid Dice score")
    return result


def aggregate(root: Path, endpoint: str) -> list[dict]:
    recipes = NATIVE if endpoint == "native" else NORMALIZED
    expected_cases = {}
    summary = []
    for model in recipes:
        scores = {
            source: read_scores(root / model / source / "per_case.csv", source)
            for source in ("totalseg", "lidc")
        }
        groups = {source: sorted(rows) for source, rows in scores.items()}
        groups["lidc_frontal"] = sorted(
            case for case, row in scores["lidc"].items() if row["plane"] == "frontal"
        )
        for cohort, ids in groups.items():
            if cohort not in expected_cases:
                expected_cases[cohort] = ids
            if len(ids) != COUNTS[cohort] or ids != expected_cases[cohort]:
                raise ValueError(f"{model}: unmatched cohort {cohort}")
        values = {cohort: [scores[cohort.split("_")[0]][case]["dice"] for case in ids]
                  for cohort, ids in groups.items()}
        if endpoint == "native" and model in {"meddino_joint", "dinov3_joint", "dinov2_joint"}:
            values["pooled"] = values["totalseg"] + values["lidc"]
        for cohort, group in values.items():
            summary.append({
                "endpoint": endpoint, "model": model, "cohort": cohort, "n": len(group),
                "mean": f"{statistics.mean(group):.6f}", "sd": f"{statistics.stdev(group):.6f}",
            })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--normalized", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (args.native or args.normalized):
        parser.error("Provide at least one endpoint")
    rows = []
    for endpoint in ("native", "normalized"):
        root = getattr(args, endpoint)
        if root:
            rows.extend(aggregate(root, endpoint))
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["endpoint", "model", "cohort", "n", "mean", "sd"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
