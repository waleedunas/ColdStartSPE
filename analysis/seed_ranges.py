"""Derive Figure 10's anonymous project-condition summaries from the authorized Deep-SE prediction file."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RELATIVE_PATH = "results/additional_estimators_v1/DeepSE_Adapted/0aed19d8632ea7eb/predictions_all_seeds.csv"


def derive(study_root, output):
    path = study_root / RELATIVE_PATH
    protocol = json.loads((ROOT / "protocols/primary.json").read_text())
    expected = next(
        v for k, v in protocol["inputs"].items() if k.endswith("/" + RELATIVE_PATH)
    )
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Deep-SE prediction checksum differs from the final run")
    original = pd.read_csv(
        ROOT / "results/sensitivity/06C_seed_sensitivity.csv", dtype={"project_id": str}
    )
    original["model"] = original.model.replace(
        {"SPERT_Stage1": "BERT", "SPERT_PPO": "SPERT"}
    )
    frame = pd.read_csv(path, dtype={"project_id": str, "issue_id": str})
    key = ["dataset", "project_id", "history_size", "regime", "source_budget", "seed"]
    if (
        len(frame) != 274914
        or set(frame.seed) != {42, 43, 44}
        or frame.duplicated(key + ["issue_id"]).any()
    ):
        raise ValueError("Unexpected Deep-SE prediction cohort")
    np.testing.assert_allclose(
        frame.absolute_error, abs(frame.actual - frame.predicted)
    )
    mae = (
        frame.groupby(key, as_index=False)
        .absolute_error.mean()
        .rename(columns={"absolute_error": "mae"})
    )
    paired = ["dataset", "project_id", "history_size", "seed"]
    local = mae.query("regime == 'LO'")[paired + ["mae"]].rename(
        columns={"mae": "local_mae"}
    )
    mixed = mae.query("regime in ['MIX','MIX-BAL']").merge(
        local, on=paired, validate="many_to_one"
    )
    mixed["relative_gain"] = (
        100
        * (mixed.local_mae - mixed.mae)
        / mixed.local_mae.where(mixed.local_mae.gt(0))
    )
    groups = mixed.groupby(key[:-1]).relative_gain
    ranges = (
        (groups.max() - groups.min())
        .where(groups.count().eq(3))
        .rename("relative_range")
        .reset_index()
    )
    ranges["model"] = "Deep-SE"
    columns = key[:-1] + ["model", "relative_range"]
    result = pd.concat([original[columns], ranges[columns]], ignore_index=True)
    if (
        len(result) != 1080
        or len(ranges) != 360
        or result.duplicated(columns[:-1]).any()
    ):
        raise ValueError("Seed-range coverage differs from the seven-estimator figure")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_root", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    derive(args.study_root, args.output_csv)
