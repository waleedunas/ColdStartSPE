"""Reconstruct the empirical tables from archived project statistics."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = [
    "Median",
    "TFIDF_Ridge",
    "TFIDF_SVR",
    "Embedding_Ridge",
    "BERT",
    "SPERT",
    "Deep-SE",
]
DATASETS = ["TAWOS", "NEO"]
HISTORY = [10, 25, 50, 100, 200]
CONFIG = ["dataset", "project_id", "model", "history_size"]
STATES = ["positive", "negative", "negligible", "inconclusive"]
BOUNDARIES = [
    "always_positive",
    "never_positive",
    "crossover",
    "nonmonotonic",
    "unresolved",
]


def read(study, filename):
    return pd.read_csv(RESULTS / study / filename, dtype={"project_id": str})


def project_gains(metrics, column):
    keys = CONFIG + ["source_budget", "regime"]
    if metrics.duplicated(keys).any():
        raise ValueError("Repeated estimator configuration")
    local = metrics.loc[metrics.regime.eq("LO"), CONFIG + [column]].rename(
        columns={column: "local"}
    )
    mixed = metrics[metrics.regime.isin(["MIX", "MIX-BAL"])].merge(
        local, on=CONFIG, validate="many_to_one"
    )
    mixed["absolute_gain"] = mixed.local - mixed[column]
    mixed["relative_gain"] = (
        100 * mixed.absolute_gain / mixed.local.where(mixed.local.gt(0))
    )
    return mixed


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    metrics = read("primary", "main_project_metrics.csv")
    gains = project_gains(metrics, "mae")
    original = read("primary", "main_project_transfer_gains.csv")
    keys = CONFIG + ["source_budget", "regime"]
    cols = ["absolute_gain", "relative_gain"]
    np.testing.assert_allclose(
        gains.set_index(keys)[cols].sort_index(),
        original.set_index(keys)[cols].sort_index(),
        atol=1e-10,
        equal_nan=True,
    )
    cohort = (
        read("design", "T1_dataset_eligibility.csv").set_index("dataset").loc[DATASETS]
    )
    counts = metrics.groupby("dataset").size()
    per_target = metrics.groupby(["dataset", "project_id"]).size()
    if per_target.nunique() != 1:
        raise ValueError("Unequal coverage across eligible primary targets")
    table2 = cohort[
        ["audited_cohort_records", "eligible_target_projects", "held_out_test_records"]
    ].copy()
    table2["primary_estimators"] = metrics.groupby("dataset").model.nunique()
    table2["configurations"] = counts
    table2["issue_configuration_errors"] = (
        table2.held_out_test_records * per_target.iloc[0]
    )
    table2.loc["Total"] = table2.sum()
    table2.loc["Total", "primary_estimators"] = len(MODELS)
    table2.to_csv(output / "table_02_cohort.csv")

    learning = read("primary", "main_local_learning.csv")
    lo = metrics.query("regime == 'LO'").pivot(
        index=["dataset", "project_id", "model"], columns="history_size", values="mae"
    )
    paired = lo[10] - lo[200]
    initial = lo[10].groupby(["dataset", "model"]).median()
    final = lo[200].groupby(["dataset", "model"]).median()
    paired_median = paired.groupby(["dataset", "model"]).median()
    table5 = pd.DataFrame(
        {"mae_10": initial, "mae_200": final, "paired_improvement": paired_median}
    )
    endpoint = learning.query("history_size == 200").set_index(["dataset", "model"])
    np.testing.assert_allclose(
        table5.paired_improvement,
        endpoint.loc[table5.index, "median_paired_improvement"],
        atol=1e-10,
    )
    table5 = table5.join(
        endpoint[["sim_improvement_lower", "sim_improvement_upper"]]
    ).reindex(
        pd.MultiIndex.from_product([DATASETS, MODELS], names=["dataset", "model"])
    )
    table5.to_csv(output / "table_05_local_learning.csv")

    inf = read("primary", "main_inference.csv")
    aggregate = inf.query("scope == 'aggregate'")
    table6 = (
        aggregate.groupby(["metric", "method", "classification"])
        .size()
        .unstack(fill_value=0)
    )
    order = pd.MultiIndex.from_product(
        [["relative", "absolute"], ["pointwise", "simultaneous", "envelope"]],
        names=["metric", "method"],
    )
    table6.reindex(index=order, columns=STATES, fill_value=0).to_csv(
        output / "table_06_aggregate.csv"
    )

    boundaries = read("primary", "main_boundaries.csv")
    project = boundaries.query(
        "scope == 'project' and method in ['simultaneous','projectwide']"
    )
    table7 = (
        project.groupby(["boundary", "metric", "method"])
        .size()
        .unstack(["metric", "method"], fill_value=0)
    )
    table7 = table7.reindex(BOUNDARIES, fill_value=0)
    table7 = table7[
        [
            ("relative", "simultaneous"),
            ("relative", "projectwide"),
            ("absolute", "simultaneous"),
            ("absolute", "projectwide"),
        ]
    ]
    table7.columns = [
        "relative_curvewise",
        "relative_projectwide",
        "absolute_curvewise",
        "absolute_projectwide",
    ]
    table7.loc["total"] = table7.sum()
    table7.to_csv(output / "table_07_boundaries.csv")

    matched = read("matched", "matched_project_mae.csv")
    matched_gains = project_gains(matched, "MAE")
    by_condition = matched_gains.groupby(
        ["model", "source_budget", "regime", "history_size"]
    )[cols].median()
    table8 = by_condition.groupby("model").median().reindex(MODELS + ["GPT2SP"])
    table8["lo_mae_200"] = (
        matched.query("regime == 'LO' and history_size == 200")
        .groupby("model")
        .MAE.median()
    )
    archived = (
        read("matched", "matched_transfer_summary.csv")
        .set_index("model")
        .loc[table8.index]
    )
    np.testing.assert_allclose(
        table8[cols],
        archived[["median_absolute_gain", "median_relative_gain"]],
        atol=1e-10,
    )
    table8.to_csv(output / "table_08_matched_estimators.csv")
    positive = read("matched", "matched_transfer_inference.csv").query(
        "scope == 'aggregate' and method == 'envelope' and model == 'GPT2SP' and classification == 'positive'"
    )
    positive = positive[
        [
            "metric",
            "source_budget",
            "regime",
            "history_size",
            "estimate",
            "lower",
            "upper",
        ]
    ]
    positive.sort_values(["metric", "source_budget", "regime", "history_size"]).to_csv(
        output / "gpt2sp_supported_conditions.csv", index=False
    )

    comp = read("primary", "main_compatibility.csv")
    pooled = (
        comp.groupby(["dataset", "project_id"])[
            ["normalized_distance", "absolute_gain", "relative_gain"]
        ]
        .median()
        .reset_index()
    )
    correlations = []
    for ds, group in pooled.groupby("dataset"):
        for m in ["relative_gain", "absolute_gain"]:
            rho = spearmanr(group.normalized_distance, group[m]).statistic
            leave_one_out = [
                spearmanr(g.normalized_distance, g[m]).statistic
                for g in (group.drop(idx) for idx in group.index)
            ]
            correlations.append(
                (ds, "median_" + m, rho, min(leave_one_out), max(leave_one_out))
            )
    corr = pd.DataFrame(
        correlations, columns=["dataset", "metric", "rho", "loo_min", "loo_max"]
    )
    archived_corr = read("primary", "main_compatibility_correlations.csv")
    sort = ["dataset", "metric"]
    np.testing.assert_allclose(
        corr.set_index(sort).sort_index(),
        archived_corr.set_index(sort).sort_index(),
        atol=1e-10,
    )
    corr.to_csv(output / "rq4_correlations.csv", index=False)
    summary = read("primary", "main_adjusted_project_summary.csv")
    summary.to_csv(output / "rq3_adjusted_project_estimates.csv", index=False)
    multiple = project.query("method == 'projectwide' and boundary == 'crossover'")
    multiple.to_csv(output / "rq3_projectwide_crossovers.csv", index=False)
    # Agreement in gain direction includes zero as a separate sign.
    sign_agreement = np.sign(original.absolute_gain) == np.sign(
        original.mdae_absolute_gain
    )
    signs = (
        original.assign(same_sign=sign_agreement)
        .groupby("dataset")
        .same_sign.agg(["sum", "count"])
    )
    signs.columns = ["matching_signs", "comparisons"]
    signs["percent"] = 100 * signs.matching_signs / signs.comparisons
    signs.to_csv(output / "rq2_secondary_gain_signs.csv")

    # In even-sized cohorts a leave-one-project-out median moves to a central order statistic.
    conditions = ["dataset", "model", "source_budget", "regime", "history_size"]
    influence = []
    for key, values in original.groupby(conditions):
        values = values.set_index("project_id").relative_gain
        observed = values.median()
        for project in values.index:
            leave_one_out = values.drop(project).median()
            influence.append(
                (*key, project, observed, leave_one_out, leave_one_out - observed)
            )
    pd.DataFrame(
        influence,
        columns=conditions
        + ["omitted_project", "median_gain_pct", "leave_one_out_pct", "change_pp"],
    ).to_csv(output / "rq2_leave_one_project_out.csv", index=False)

    agreement = aggregate.query(
        "method == 'simultaneous' and metric == 'relative'"
    ).pivot(
        index=["model", "source_budget", "regime", "history_size"],
        columns="dataset",
        values="classification",
    )
    agreement["agree"] = agreement.TAWOS == agreement.NEO
    agreement.to_csv(output / "rq2_between_dataset_agreement.csv")
    print(
        f"Table 2: {len(metrics):,} primary configurations; {len(gains):,} matched mixed-versus-local gains."
    )
    print(
        f"Table 5: {(final < initial).sum()} of {len(initial)} observed endpoint medians decreased."
    )
    print(
        "Table 6, simultaneous intervals:",
        aggregate.query("method == 'simultaneous'")
        .groupby(["metric", "classification"])
        .size()
        .to_dict(),
    )
    print(f"Table 7: {len(multiple)} project-wide crossover curves.")
    print(
        "Table 8, supported GPT2SP conditions:",
        positive.metric.value_counts().to_dict(),
    )
