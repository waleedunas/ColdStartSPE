"""Recompute the intervals and curve classifications from the deposited bootstrap arrays."""

import hashlib
import json

import numpy as np
import pandas as pd

from .tables import HISTORY, ROOT, read

DRAW_COUNT = 10000
CONDITION_KEY = [
    "dataset",
    "scope",
    "project_id",
    "model",
    "metric",
    "method",
    "source_budget",
    "regime",
    "history_size",
]
PROJECT_KEY = ["dataset", "project_id", "metric"]
MARGINS = {"relative": 5.0, "absolute": 0.10}


def state(lo, hi, margin):
    if not np.isfinite([lo, hi]).all():
        return "inconclusive"
    if lo > margin:
        return "positive"
    if hi < -margin:
        return "negative"
    if lo >= -margin and hi <= margin:
        return "negligible"
    return "inconclusive"


def boundary(states):
    if all(s == "positive" for s in states):
        return "always_positive"
    nonpositive = {"negative", "negligible"}
    if all(s in nonpositive for s in states):
        return "never_positive"
    for i in range(1, len(states) - 1):
        if states[i - 1] == "positive" and all(s in nonpositive for s in states[i:]):
            return "crossover"
    if "inconclusive" in states:
        return "unresolved"
    return "nonmonotonic"


def radius(draws, observed):
    """95th percentile of each replicate's maximum absolute deviation over one family."""
    if not np.isfinite(observed).all() or not np.isfinite(draws).all():
        return np.nan
    delta = np.abs(draws - observed).reshape(len(draws), -1)
    return np.percentile(delta.max(axis=1), 95)


def compare(actual, expected, keys):
    """Validate every row by its scientific key, including undefined endpoints."""
    a = actual.set_index(keys, verify_integrity=True).sort_index()
    b = expected.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(a.index, b.index)
    if set(a.columns) != set(b.columns):
        raise ValueError(f"Column difference: {set(a.columns) ^ set(b.columns)}")
    for col in b:
        if pd.api.types.is_numeric_dtype(b[col]):
            np.testing.assert_allclose(
                a[col], b[col], atol=1e-9, rtol=1e-10, equal_nan=True, err_msg=col
            )
        else:
            pd.testing.assert_series_equal(
                a[col], b[col], check_dtype=False, check_exact=True
            )


def scope_rows(ds, pid, scope, draws, point, models, metrics, conds, wide_name):
    rows = []
    curves = []
    for k, metric in enumerate(metrics):
        wide = radius(draws[:, k], point[k]) if scope == "project" else np.nan
        methods = [
            "pointwise",
            "simultaneous",
            "envelope" if scope == "aggregate" else wide_name,
        ]
        for mi, model in enumerate(models):
            for start in range(0, len(conds), len(HISTORY)):
                ix = slice(start, start + len(HISTORY))
                p = point[k, mi, ix]
                d = draws[:, k, mi, ix]
                # A missing constituent draw keeps the corresponding interval undefined.
                low, high = np.percentile(d, [2.5, 97.5], axis=0)
                rad = radius(d, p)
                intervals = {
                    "pointwise": (low, high),
                    "simultaneous": (p - rad, p + rad),
                    "envelope": (np.minimum(low, p - rad), np.maximum(high, p + rad)),
                    wide_name: (p - wide, p + wide),
                }
                budget, regime, _ = conds[start]
                if [(b, r, int(n)) for b, r, n in conds[ix]] != [
                    (budget, regime, n) for n in HISTORY
                ]:
                    raise ValueError("Unexpected local history order in bank")
                for method in methods:
                    lower, upper = intervals[method]
                    common = dict(
                        dataset=ds,
                        scope=scope,
                        project_id=pid,
                        model=model,
                        metric=metric,
                        method=method,
                        source_budget=budget,
                        regime=regime,
                    )
                    states = []
                    for j, n in enumerate(HISTORY):
                        s = state(lower[j], upper[j], MARGINS[metric])
                        states.append(s)
                        rows.append(
                            {
                                **common,
                                "history_size": n,
                                "estimate": p[j],
                                "lower": lower[j],
                                "upper": upper[j],
                                "classification": s,
                            }
                        )
                    curves.append(
                        {
                            **common,
                            "boundary": boundary(states),
                            "states": "|".join(states),
                        }
                    )
    return rows, curves


def project_summary(ds, pid, boot, obs, metrics, projects):
    rows = []
    for k, metric in enumerate(metrics):
        values = np.median(boot[:, k], axis=(1, 2))
        level = 0.05 / (2 * projects)
        lo, hi, adj_lo, adj_hi = np.quantile(values, [0.025, 0.975, level, 1 - level])
        rows.append(
            dict(
                dataset=ds,
                project_id=pid,
                metric=metric,
                conditions=obs[k].size,
                estimate=np.median(obs[k]),
                lower=lo,
                upper=hi,
                adjusted_lower=adj_lo,
                adjusted_upper=adj_hi,
                classification=state(adj_lo, adj_hi, MARGINS[metric]),
            )
        )
    return rows


def local_learning(ds, z, models, results):
    rows = []
    m = results[(results.dataset == ds) & (results.regime == "LO")]
    acc = z["accuracy"]
    imp = z["improvement"]
    for mi, name in enumerate(models):
        local = m[m.model.eq(name)].pivot(
            index="project_id", columns="history_size", values="mae"
        )[HISTORY]
        point = local.median().to_numpy()
        paired = np.median(local.to_numpy()[:, :1] - local.to_numpy(), axis=0)
        rad = radius(imp[:, mi, 1:], paired[1:])
        mae_lo, mae_hi = np.percentile(acc[:, mi, 2:7], [2.5, 97.5], axis=0)
        imp_lo, imp_hi = np.percentile(imp[:, mi, :], [2.5, 97.5], axis=0)
        for j, n in enumerate(HISTORY):
            lo, hi = (paired[j] - rad, paired[j] + rad) if j else (np.nan, np.nan)
            rows.append(
                dict(
                    dataset=ds,
                    model=name,
                    history_size=n,
                    median_project_mae=point[j],
                    mae_ci_lower=mae_lo[j],
                    mae_ci_upper=mae_hi[j],
                    median_paired_improvement=paired[j],
                    improvement_ci_lower=imp_lo[j],
                    improvement_ci_upper=imp_hi[j],
                    sim_improvement_lower=lo,
                    sim_improvement_upper=hi,
                    learning_class=state(lo, hi, 0.1) if j else "reference",
                )
            )
    return rows


def endpoint_contrasts(ds, aggregate, point, metrics, models, conds):
    rows = []
    for start in range(0, len(conds), 5):
        budget, regime, _ = conds[start]
        j = start + 4
        for k, metric in enumerate(metrics):
            for m, model in enumerate(models):
                delta = aggregate[:, k, m, j] - aggregate[:, k, m, start]
                lo, hi = np.percentile(delta, [2.5, 97.5])
                rows.append(
                    dict(
                        dataset=ds,
                        metric=metric,
                        model=model,
                        source_budget=budget,
                        regime=regime,
                        endpoint_difference=point[k, m, j] - point[k, m, start],
                        pointwise_lower=lo,
                        pointwise_upper=hi,
                        excludes_zero=(lo > 0 or hi < 0),
                    )
                )
    return rows


def matched_contrasts(z, models, metrics, conds):
    out = []
    point = z["contrast_point"]
    draws = z["contrast"]
    for k, metric in enumerate(metrics):
        rad = radius(draws[:, k], point[k])
        for mi, model in enumerate(models[:-1]):
            for j, (budget, regime, n) in enumerate(conds):
                p = point[k, mi, j]
                lo = p - rad
                hi = p + rad
                out.append(
                    dict(
                        comparator=model,
                        metric=metric,
                        source_budget=budget,
                        regime=regime,
                        history_size=int(n),
                        estimate=p,
                        lower=lo,
                        upper=hi,
                        classification=state(lo, hi, 0),
                    )
                )
    return out


def replay_bank(path, cohort, protocol):
    with path.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != protocol["outputs"][path.name]
        ):
            raise ValueError(f"Checksum mismatch for {path.name}")
    output = {
        key: []
        for key in [
            "inference",
            "boundaries",
            "summary",
            "learning",
            "endpoints",
            "contrasts",
        ]
    }
    primary = cohort == "primary"
    ds = path.name.split("_")[0] if primary else "TAWOS"
    with np.load(path, allow_pickle=False) as z:
        models = z["models"].tolist()
        metrics = z["metrics"].tolist()
        conds = z["conditions"].tolist()
        pids = z["project_ids"].tolist()
        obs = z["observed"]
        agg = z["aggregate"]
        point = np.median(obs, axis=0)
        if (
            models != protocol["models"]
            or len(agg) != DRAW_COUNT
            or metrics != ["relative", "absolute"]
        ):
            raise ValueError(f"Unexpected bank layout in {path.name}")
        wide = "projectwide" if primary else "eight_model_projectwide"
        rows, curves = scope_rows(
            ds,
            "ALL" if primary else "ALL_SIX",
            "aggregate",
            agg,
            point,
            models,
            metrics,
            conds,
            wide,
        )
        output["inference"].extend(rows)
        output["boundaries"].extend(curves)
        banks = z["project_bootstrap" if primary else "project"]
        for i, pid in enumerate(pids):
            rows, curves = scope_rows(
                ds, str(pid), "project", banks[i], obs[i], models, metrics, conds, wide
            )
            output["inference"].extend(rows)
            output["boundaries"].extend(curves)
            if primary:
                output["summary"].extend(
                    project_summary(ds, str(pid), banks[i], obs[i], metrics, len(pids))
                )
        if primary:
            output["learning"] = local_learning(
                ds, z, models, read("primary", "main_project_metrics.csv")
            )
            output["endpoints"] = endpoint_contrasts(
                ds, agg, point, metrics, models, conds
            )
        else:
            output["contrasts"] = matched_contrasts(z, models, metrics, conds)
    return output


def run(out, which, bank_dir):
    out.mkdir(parents=True, exist_ok=True)
    cohorts = ["primary", "matched"] if which == "all" else [which]
    for cohort in cohorts:
        primary = cohort == "primary"
        names = (
            ["TAWOS_bootstrap.npz", "NEO_bootstrap.npz"]
            if primary
            else ["matched_bootstrap_draws.npz"]
        )
        for name in names:
            if not (bank_dir / name).is_file():
                raise FileNotFoundError(
                    f"Missing {name} in {bank_dir}. See docs/bootstrap.md for the Zenodo files."
                )
        protocol = json.loads((ROOT / "protocols" / (cohort + ".json")).read_text())
        parts = [replay_bank(bank_dir / name, cohort, protocol) for name in names]
        targets = {
            "inference": (
                "main_inference.csv" if primary else "matched_transfer_inference.csv",
                CONDITION_KEY,
            ),
            "boundaries": (
                "main_boundaries.csv" if primary else "matched_transfer_boundaries.csv",
                CONDITION_KEY[:-1],
            ),
        }
        if primary:
            targets.update(
                summary=("main_adjusted_project_summary.csv", PROJECT_KEY),
                learning=(
                    "main_local_learning.csv",
                    ["dataset", "model", "history_size"],
                ),
                endpoints=(
                    "revised_endpoint_contrasts.csv",
                    ["dataset", "metric", "model", "source_budget", "regime"],
                ),
            )
        else:
            targets["contrasts"] = (
                "gpt2sp_paired_gain_contrasts.csv",
                ["comparator", "metric", "source_budget", "regime", "history_size"],
            )
        for item, (name, keys) in targets.items():
            rows = pd.DataFrame([row for part in parts for row in part[item]])
            expected = read(cohort, name)
            compare(rows, expected, keys)
            rows.reindex(columns=expected.columns).to_csv(out / name, index=False)
            print(f"Matched {len(rows):,} rows: {name}")
