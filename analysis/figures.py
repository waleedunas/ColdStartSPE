"""Plot the main-paper figures from project summaries and interval estimates."""

import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import SymLogNorm
from matplotlib.lines import Line2D

from . import revised_figures
from .tables import DATASETS, HISTORY, MODELS, ROOT, read

NAMES = [
    "Median",
    "TF-IDF Ridge",
    "TF-IDF SVR",
    "Embedding Ridge",
    "BERT",
    "SPERT",
    "Deep-SE",
]
STYLE = ["o-", "s--", "^-.", "D:", "v-", "P--", "X-."]
COLORS = ["#444444", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#4B58A8", "#9C6B29"]
REGIMES = [("all", "MIX"), ("all", "MIX-BAL"), ("fixed", "MIX"), ("fixed", "MIX-BAL")]
X = np.arange(len(HISTORY))


def save(fig, out, stem):
    fig.savefig(out / (stem + ".pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def legends(fig):
    handles = [
        Line2D([], [], color=c, marker=s[0], linestyle=s[1:], label=n, markersize=4)
        for n, c, s in zip(NAMES, COLORS, STYLE)
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)


def line(ax, rows, column, model, i):
    curve = rows.loc[rows.model.eq(model)].set_index("history_size").reindex(HISTORY)
    ax.plot(X, curve[column], STYLE[i], color=COLORS[i], linewidth=1.2, markersize=3.7)


def histories(ax):
    ax.set_xticks(X, HISTORY)
    ax.set_xlabel("Local labels")
    ax.grid(axis="y", alpha=0.18)


def local_and_transfer(out):
    local = read("primary", "main_local_learning.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), layout="constrained")
    for ax, ds in zip(axes, DATASETS):
        for i, m in enumerate(MODELS):
            line(ax, local[local.dataset.eq(ds)], "median_project_mae", m, i)
        ax.set_title(ds)
        ax.set_ylabel("Median project MAE (SP)")
        histories(ax)
    legends(fig)
    save(fig, out, "S4_local_learning_overview")

    inf = read("primary", "main_inference.csv").query(
        "scope == 'aggregate' and method == 'simultaneous' and metric == 'relative'"
    )
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.2), layout="constrained", sharey=True)
    for row, ds in zip(axes, DATASETS):
        for col, (ax, (b, r)) in enumerate(zip(row, REGIMES)):
            sel = inf[
                (inf.dataset == ds) & (inf.source_budget == b) & (inf.regime == r)
            ]
            ax.axhspan(-5, 5, color=".9")
            ax.axhline(0, color=".4", lw=0.6)
            for i, m in enumerate(MODELS):
                line(ax, sel, "estimate", m, i)
            ax.set_title(f"{ds}\n{b.capitalize()} / {r}")
            if col == 0:
                ax.set_ylabel("Relative gain (%)")
            histories(ax)
    legends(fig)
    save(fig, out, "S4_aggregate_overview")


def project_plots(out):
    f = read("primary", "main_adjusted_project_summary.csv").query(
        "metric == 'relative'"
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(8.4, 4.2), layout="constrained", sharex=True
    )
    palette = {
        "positive": "#18765C",
        "negative": "#AA4238",
        "negligible": "#54717D",
        "inconclusive": "#888888",
    }
    for ax, ds in zip(axes, DATASETS):
        g = f[f.dataset.eq(ds)].sort_values("estimate")
        ax.axvspan(-5, 5, color=".9")
        ax.axvline(0, color=".4", lw=0.8)
        for i, r in enumerate(g.itertuples()):
            color = palette[r.classification]
            ax.hlines(i, r.adjusted_lower, r.adjusted_upper, color=color, lw=1.3)
            ax.vlines(
                [r.adjusted_lower, r.adjusted_upper],
                i - 0.09,
                i + 0.09,
                color=color,
                lw=1,
            )
            ax.plot(r.estimate, i, "o", ms=4, color=color)
        ax.set_yticks(np.arange(len(g)), g.project_id)
        ax.set_title(ds)
        ax.set_xlabel("Median relative gain (%)")
        ax.set_ylabel("Project ID")
    save(fig, out, "S4_adjusted_project_summary")

    gains = read("primary", "main_project_transfer_gains.csv")
    grid = (
        gains.groupby(["dataset", "project_id", "model"])
        .relative_gain.median()
        .unstack("model")
    )
    limit = np.nanmax(abs(grid.to_numpy()))
    norm = SymLogNorm(linthresh=1, vmin=-limit, vmax=limit)
    cmap = plt.get_cmap("RdBu")
    fig, axes = plt.subplots(
        2, 1, figsize=(7, 7.8), layout="constrained", height_ratios=[12, 6]
    )
    for ax, ds in zip(axes, DATASETS):
        values = grid.loc[ds, MODELS].sort_index(key=lambda idx: idx.astype(int))
        im = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
        ax.set_yticks(np.arange(len(values)), values.index)
        ax.set_xticks(np.arange(len(MODELS)), NAMES, rotation=40, ha="right")
        ax.set_ylabel("Project ID")
        ax.set_title(ds)
        for (row, col), value in np.ndenumerate(values.to_numpy()):
            red, green, blue, _ = cmap(norm(value))
            brightness = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            ax.text(
                col,
                row,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color="black" if brightness > 0.52 else "white",
            )
    fig.colorbar(im, ax=axes, label="Median relative gain (%)", shrink=0.75)
    save(fig, out, "S6_heterogeneity")


def compatibility_and_seeds(out):
    comp = (
        read("primary", "main_compatibility.csv")
        .groupby(["dataset", "project_id"], as_index=False)
        .agg(
            distance=("normalized_distance", "median"), gain=("relative_gain", "median")
        )
    )
    corr = (
        read("primary", "main_compatibility_correlations.csv")
        .query("metric == 'median_relative_gain'")
        .set_index("dataset")
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), layout="constrained")
    for ax, ds in zip(axes, DATASETS):
        g = comp[comp.dataset.eq(ds)]
        ax.scatter(g.distance, g.gain, color="#15527b", s=28)
        ax.axhline(0, color=".4", lw=0.7)
        ax.set_title(f"{ds} (n={len(g)}, Spearman rho={corr.loc[ds, 'rho']:.3f})")
        ax.set_xlabel("Normalized Wasserstein distance")
        ax.set_ylabel("Project median relative gain (%)")
        ax.grid(alpha=0.18)
    save(fig, out, "F6_source_target_compatibility_revised")
    seeds = read("sensitivity", "seed_ranges.csv")
    models = ["BERT", "SPERT", "Deep-SE"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), layout="constrained")
    for ax, ds in zip(axes, DATASETS):
        g = seeds[seeds.dataset.eq(ds)]
        values = [g.loc[g.model.eq(m), "relative_range"].dropna() for m in models]
        boxes = ax.boxplot(
            values,
            tick_labels=models,
            showfliers=True,
            patch_artist=True,
            medianprops={"color": "#153f58"},
        )
        for patch in boxes["boxes"]:
            patch.set_facecolor("#b4cddd")
        ax.set_title(ds)
        ax.set_ylabel("Across-seed relative gain range (pp)")
        ax.grid(axis="y", alpha=0.2)
    save(fig, out, "F8_neural_seed_sensitivity_revised")


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    shutil.copyfile(
        ROOT / "figures/F1_overall_research_workflow.pdf",
        out / "F1_overall_research_workflow.pdf",
    )
    local_and_transfer(out)
    project_plots(out)
    compatibility_and_seeds(out)
    revised_figures.render(out)
    expected = set(pd.read_csv(ROOT / "figures/index.csv").filename)
    missing = expected - {f.name for f in out.glob("*.pdf")}
    if missing:
        raise RuntimeError(f"Missing figure files: {sorted(missing)}")
    print("Figures 1–11:", len(expected), "PDF files.")
