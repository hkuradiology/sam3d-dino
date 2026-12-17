"""Summarize cohort demographics and generate held-out Dice subgroup plots."""

import argparse
import csv
import json
import statistics
from pathlib import Path

from data.datasets import make_splits

AGE_BANDS = ("<40", "40-49", "50-59", "60-69", "70+")


def age_group(age: float) -> str:
    return AGE_BANDS[sum(age >= lower for lower in (40, 50, 60, 70))]


def demographics(path: Path) -> dict[str, tuple[float | None, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if stream.readline().count(";") > 1:
            stream.seek(0)
            rows = csv.DictReader(stream, delimiter=";")
            return {row["image_id"]: (float(row["age"]) if row["age"].strip() else None, row["gender"])
                    for row in rows}
        stream.seek(0)
        rows = csv.DictReader(stream)
        return {row["case_id"]: (float(row["age"]) if row["age"].strip() else None, row["sex"])
                for row in rows}


def clinical_demographics(dicom_root: Path, case_ids: list[str]) -> dict[str, tuple[float | None, str]]:
    import pydicom

    lookup = {}
    tags = ("PatientAge", "PatientSex", "PatientSize", "PatientWeight")
    for case_id in case_ids:
        patient = dicom_root / case_id
        if not patient.is_dir():
            raise FileNotFoundError(f"Missing LIDC DICOM patient directory: {patient}")
        candidates = [next(iter(sorted(patient.glob(pattern))), None)
                      for pattern in ("**/CT_*/*.dcm", "**/SR_*/*.dcm", "**/DX_*/*.dcm",
                                      "**/SEG_*/*.dcm", "**/*.dcm")]
        best, completeness = None, 0
        for path in dict.fromkeys(path for path in candidates if path is not None):
            fields = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=list(tags))
            count = sum(bool(str(fields.get(tag, "")).strip()) for tag in tags)
            if count > completeness:
                best, completeness = fields, count
            if completeness == len(tags):
                break
        age = str(best.get("PatientAge", "")).strip() if best is not None else ""
        sex = str(best.get("PatientSex", "")).strip() if best is not None else ""
        lookup[case_id] = (float(age.removesuffix("Y")) if age.removesuffix("Y").isdigit() else None, sex)
    return lookup


def cohort_summary(root: Path, source: str, lookup: dict[str, tuple[float | None, str]]) -> dict:
    assigned, used = make_splits(root, source)
    ids = assigned["train"] + assigned["val"] + assigned["test"]
    values = [lookup[case_id] for case_id in ids]
    ages = [age for age, _ in values if age is not None]
    female = sum(sex.strip().upper() in {"F", "FEMALE"} for _, sex in values)
    male = sum(sex.strip().upper() in {"M", "MALE"} for _, sex in values)
    return {
        "n": len(ids), "assigned": {split: len(cases) for split, cases in assigned.items()},
        "retained": {split: len(cases) for split, cases in used.items()},
        "age_mean": statistics.mean(ages) if ages else None,
        "age_range": [min(ages), max(ages)] if ages else None,
        "age_missing": len(ids) - len(ages), "female": female, "male": male,
        "sex_missing": len(ids) - female - male,
    }


def plot_subgroups(scores: list[tuple[str, float, float | None, str]], out: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    colors = {"totalseg": "#3176a5", "lidc": "#d77748"}
    for j, (source, color) in enumerate(colors.items()):
        offset = (j - 0.5) * 0.28
        for i, label in enumerate(("Female", "Male")):
            scores_in_group = [d for s, d, _, sex in scores if s == source and sex.upper() in {label.upper(), label[0]}]
            if scores_in_group:
                axes[0].boxplot(scores_in_group, positions=[i + offset], widths=0.25, patch_artist=True,
                                manage_ticks=False, boxprops={"facecolor": color})
        for i, label in enumerate(AGE_BANDS):
            scores_in_group = [d for s, d, age, _ in scores if s == source and age is not None and age_group(age) == label]
            if scores_in_group:
                sd = statistics.stdev(scores_in_group) if len(scores_in_group) > 1 else None
                axes[1].errorbar(i + offset, statistics.mean(scores_in_group), yerr=sd, color=color, fmt="o", capsize=3)
    axes[0].set(xticks=range(2), xticklabels=["Female", "Male"], ylabel="Native-grid Dice", ylim=(0, 1))
    axes[1].set(xticks=range(len(AGE_BANDS)), xticklabels=AGE_BANDS, xlabel="Age, years", ylim=(0, 1))
    axes[1].legend(handles=[Patch(color=color, label=source) for source, color in colors.items()])
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for source in ("totalseg", "lidc"):
        parser.add_argument(f"--{source}", type=Path, required=True, help="Prepared dataset root")
        parser.add_argument(f"--{source}-scores", type=Path, required=True, help="Native-grid per_case.csv")
    parser.add_argument("--totalseg-demographics", type=Path, required=True, help="Original TotalSegmentator meta.csv")
    clinical = parser.add_mutually_exclusive_group(required=True)
    clinical.add_argument("--lidc-demographics", type=Path, help="Local CSV with case_id, age, sex")
    clinical.add_argument("--lidc-dicoms", type=Path, help="Recover demographics locally from LIDC headers")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scores = []
    summary = {}
    for source in ("totalseg", "lidc"):
        csv_path = getattr(args, f"{source}_demographics")
        if csv_path:
            lookup = demographics(csv_path)
        else:
            assigned, _ = make_splits(args.lidc, "lidc")
            lookup = clinical_demographics(args.lidc_dicoms, [case for ids in assigned.values() for case in ids])
        summary[source] = cohort_summary(getattr(args, source), source, lookup)
        with getattr(args, f"{source}_scores").open(newline="") as stream:
            for row in csv.DictReader(stream):
                age, sex = lookup[row["case_id"]]
                scores.append((source, float(row["dice"]), age, sex))
    (args.out / "cohort_demographics.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_subgroups(scores, args.out / "dice_subgroups.png")


if __name__ == "__main__":
    main()
