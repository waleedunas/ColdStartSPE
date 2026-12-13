"""Regenerate the four revised manuscript figures from the same tables as the author Colab."""

import matplotlib.pyplot as plt
import numpy as np

from .tables import read

models = [
    "Median",
    "TFIDF_Ridge",
    "TFIDF_SVR",
    "Embedding_Ridge",
    "BERT",
    "SPERT",
    "Deep-SE",
]
labels = dict(
    zip(
        models + ["GPT2SP"],
        [
            "Median",
            "TF-IDF Ridge",
            "TF-IDF SVR",
            "Embedding Ridge",
            "BERT",
            "SPERT",
            "Deep-SE",
            "GPT2SP",
        ],
    )
)
datasets = ["TAWOS", "NEO"]
histories = [10, 25, 50, 100, 200]
xx = np.arange(5)
regimes = [("all", "MIX"), ("fixed", "MIX-BAL"), ("all", "MIX-BAL"), ("fixed", "MIX")]


def xaxis(ax):
    ax.set_xticks(xx, [str(x) for x in histories])
    ax.grid(axis="y", alpha=0.17)


def reference(ax):
    ax.axhspan(-5, 5, color="#d9d9d9", alpha=0.7)
    ax.axhline(0, color=".35", lw=0.6)


def curve(v):
    v = v.sort_values("history_size")
    assert v.history_size.tolist() == histories
    return v


def plot_band(ax, v, point="estimate", lower="lower", upper="upper", color="#15527b"):
    ax.fill_between(
        xx,
        v[lower].to_numpy(float),
        v[upper].to_numpy(float),
        color="#7da9c4",
        alpha=0.35,
    )
    ax.plot(xx, v[point].to_numpy(float), "o-", color=color, lw=1.4, ms=3)


def render(out):
    inf = read("primary", "main_inference.csv")
    recent = read("temporal", "recent_revalidation_summary.csv")
    rolling = read("temporal", "rolling_revalidation_summary.csv")

    def save(fig, name):
        fig.savefig(out / (name + ".pdf"))
        plt.close(fig)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    agg = inf.query(
        'scope=="aggregate" and method=="simultaneous" and metric=="relative"'
    )
    assert len(agg) == 280

    names = {
        ("all", "MIX"): "S6_all_mix_intervals",
        ("all", "MIX-BAL"): "S7_all_balanced_intervals",
        ("fixed", "MIX"): "S7_fixed_mix_intervals",
        ("fixed", "MIX-BAL"): "S6_fixed_balanced_intervals",
    }
    for (budget, regime), name in names.items():
        q = agg.query("source_budget==@budget and regime==@regime")
        fig = plt.figure(figsize=(8.5, 5.55))
        grid = fig.add_gridspec(
            6,
            4,
            height_ratios=[0.25, 1, 1, 0.25, 1, 1],
            left=0.10,
            right=0.985,
            bottom=0.11,
            top=0.98,
            hspace=0.84,
            wspace=0.23,
        )
        shared = None
        for i, ds in enumerate(datasets):
            heading = fig.add_subplot(grid[3 * i, :])
            heading.axis("off")
            heading.text(
                0.5, 0.5, ds, ha="center", va="center", weight="bold", fontsize=11
            )
            for j, model in enumerate(models):
                ax = fig.add_subplot(grid[3 * i + 1 + j // 4, j % 4], sharey=shared)
                if shared is None:
                    shared = ax
                v = curve(q.query("dataset==@ds and model==@model"))
                reference(ax)
                plot_band(ax, v)
                xaxis(ax)
                ax.tick_params(
                    labelleft=(j % 4 == 0), labelbottom=(j >= 4), labelsize=8
                )
                ax.set_title(labels[model], fontsize=9, pad=3)
        fig.supxlabel("Local labels", fontsize=11, y=0.015)
        fig.supylabel("Median relative gain (%)", fontsize=10, x=0.012)
        save(fig, name)

    v = inf.query(
        'scope=="project" and method=="projectwide" and dataset=="TAWOS" and project_id=="28" and model=="Median" and regime=="MIX" and metric=="relative"'
    )
    a = curve(v.query('source_budget=="all"'))
    b = curve(v.query('source_budget=="fixed"'))
    assert (
        a.classification.tolist()
        == b.classification.tolist()
        == ["negligible", "positive", "positive", "negligible", "negligible"]
    )
    np.testing.assert_allclose(
        a[["estimate", "lower", "upper"]], b[["estimate", "lower", "upper"]]
    )

    fig, ax = plt.subplots(figsize=(3.48, 2.35), layout="constrained")
    reference(ax)
    ax.errorbar(
        xx,
        a.estimate,
        yerr=[a.estimate - a.lower, a.upper - a.estimate],
        fmt="o-",
        color="#0072B2",
        capsize=3,
        markersize=4,
    )
    xaxis(ax)
    ax.set_xlabel("Local labels")
    ax.set_ylabel("Relative gain (%)")
    ax.set_title("TAWOS 28 | Median | MIX", fontsize=10)
    save(fig, "S4_localized_crossover")

    HISTORY = histories

    def history_axis(ax):

        ax.set_xscale("log")
        ax.set_xticks(HISTORY)
        ax.set_xticklabels(HISTORY)
        ax.set_xlim(8, 250)
        ax.set_xlabel("Local labels")
        ax.grid(axis="y", alpha=0.18)

    def transfer_reference(ax, margin=5):

        ax.axhspan(-margin, margin, color="grey", alpha=0.12, zorder=0)

        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

    def label_panels(axes):

        for i, ax in enumerate(np.asarray(axes).ravel()):
            ax.text(
                0.02,
                0.98,
                f"({chr(97 + i)})",
                transform=ax.transAxes,
                va="top",
                fontweight="bold",
            )

    # ==========================================
    negative = recent.loc[
        recent["aligned_recent_absolute_gain_class"].eq("negative")
    ].sort_values("history_size")

    negligible = rolling.loc[
        rolling["aligned_absolute_class"].eq("negligible")
    ].sort_values("history_size")

    assert len(negative) == 5
    assert len(negligible) == 5

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), constrained_layout=True)

    transfer_reference(axes[0], margin=0.10)

    axes[0].plot(
        negative["history_size"],
        negative["aligned_recent_absolute_gain_estimate"],
        marker="o",
        color="#D55E00",
    )

    axes[0].fill_between(
        negative["history_size"].to_numpy(),
        negative["aligned_recent_absolute_gain_sim_lower"].to_numpy(),
        negative["aligned_recent_absolute_gain_sim_upper"].to_numpy(),
        color="#D55E00",
        alpha=0.18,
    )

    axes[0].set_title("Recent history: Embedding Ridge\nTAWOS, fixed, MIX")

    transfer_reference(axes[1], margin=0.10)

    axes[1].plot(
        negligible["history_size"],
        negligible["aligned_absolute_estimate"],
        marker="o",
        color="#0072B2",
    )

    axes[1].fill_between(
        negligible["history_size"].to_numpy(),
        negligible["aligned_absolute_sim_lower"].to_numpy(),
        negligible["aligned_absolute_sim_upper"].to_numpy(),
        color="#0072B2",
        alpha=0.18,
    )

    axes[1].set_title("Rolling origin: Median\nTAWOS, all-source, MIX-BAL")

    for ax in axes:
        history_axis(ax)

        ax.set_ylabel("Median absolute MAE gain (story points)")

    label_panels(axes)

    fig.suptitle("Non-inconclusive absolute-gain robustness findings")

    save(fig, "F7_robustness_findings")
