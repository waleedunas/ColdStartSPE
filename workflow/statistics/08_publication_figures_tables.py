# Automatically recovered from the research notebook.
# INTERNAL SCRIPT DRAFT -- NOT YET EXECUTION VALIDATED.
# Use only a separate disposable reproduction workspace.

import os as _replication_os
from pathlib import Path as _ReplicationPath

if "COLDSTART_ROOT" not in _replication_os.environ:
    raise RuntimeError(
        "Set COLDSTART_ROOT to a separate reproduction workspace."
    )

_REPLICATION_ROOT = _ReplicationPath(
    _replication_os.environ["COLDSTART_ROOT"]
).expanduser().resolve()

if str(_REPLICATION_ROOT).startswith("/content/drive/"):
    raise RuntimeError(
        "Do not run draft scripts against mounted Google Drive."
    )

if not _REPLICATION_ROOT.is_dir():
    raise RuntimeError("Reproduction workspace does not exist.")


import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

from pathlib import Path
from matplotlib.patches import Rectangle




ROOT = Path(str(_REPLICATION_ROOT))
RESULTS = ROOT / 'results'

FROZEN = RESULTS / 'frozen_publication'

MAIN = RESULTS / 'controlled_regeneration/caf0ffcdc4cf72d8'
ALIGN = MAIN / 'robustness_alignment/dd7cfc84ddc3627f'
ANALYSES = MAIN / 'final_analyses'

FIGURES = ROOT / 'figures/publication'
TABLES = ROOT / 'tables/publication'

FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

HISTORY = [10, 25, 50, 100, 200]

MODELS = [
    'Median',
    'TFIDF_Ridge',
    'TFIDF_SVR',
    'Embedding_Ridge',
    'SPERT_Stage1',
    'SPERT_PPO'
]

MODEL_NAMES = {
    'Median': 'Median',
    'TFIDF_Ridge': 'TF-IDF Ridge',
    'TFIDF_SVR': 'TF-IDF SVR',
    'Embedding_Ridge': 'Embedding Ridge',
    'SPERT_Stage1': 'SPERT Stage 1',
    'SPERT_PPO': 'SPERT PPO'
}

DATASETS = ['TAWOS', 'NEO']

COLORS = {
    'TAWOS': '#0072B2',
    'NEO': '#D55E00'
}

mpl.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'legend.fontsize': 8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.facecolor': 'white'
})

created_figures = []
created_tables = []

print("=== PUBLICATION FIGURE AND TABLE GENERATION ===")

# ==========================================
# 1. VERIFY THE FROZEN ARTIFACT REGISTRY
# ==========================================

def sha256(path):
    digest = hashlib.sha256()

    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            digest.update(block)

    return digest.hexdigest()


freeze = json.loads(
    (FROZEN / 'publication_freeze.json').read_text()
)

registry_path = FROZEN / 'canonical_artifact_registry.csv'

assert sha256(registry_path) == freeze['registry_sha256']

registry = pd.read_csv(registry_path)

assert registry['relative_path'].is_unique

for row in registry.itertuples(index=False):

    path = ROOT / row.relative_path

    assert path.is_file()
    assert path.stat().st_size == row.bytes
    assert sha256(path) == row.sha256

print("Frozen artifacts verified:", len(registry))


def save_figure(fig, name):

    pdf = FIGURES / f'{name}.pdf'
    png = FIGURES / f'{name}.png'

    fig.savefig(pdf, bbox_inches='tight')
    fig.savefig(png, dpi=600, bbox_inches='tight')

    plt.close(fig)

    assert pdf.stat().st_size > 0
    assert png.stat().st_size > 0

    created_figures.append(name)

    print("Figure saved:", name)


def save_table(frame, name):

    path = TABLES / f'{name}.csv'

    frame.to_csv(path, index=False)

    created_tables.append(name)

    print("Table saved:", name, "| Rows:", len(frame))


def history_axis(ax):

    ax.set_xscale('log')
    ax.set_xticks(HISTORY)
    ax.set_xticklabels(HISTORY)
    ax.set_xlim(8, 250)
    ax.set_xlabel('Local history size')
    ax.grid(axis='y', alpha=0.18)


def transfer_reference(ax, margin=5):

    ax.axhspan(
        -margin, margin,
        color='grey', alpha=0.12,
        zorder=0
    )

    ax.axhline(
        0, color='black',
        linewidth=0.8,
        linestyle='--'
    )


def label_panels(axes):

    for i, ax in enumerate(np.asarray(axes).ravel()):

        ax.text(
            0.02, 0.98,
            f'({chr(97+i)})',
            transform=ax.transAxes,
            va='top',
            fontweight='bold'
        )

# ==========================================
# 2. LOAD CANONICAL RESULTS
# ==========================================

stats = pd.read_csv(
    MAIN / 'statistical_revalidation_summary.csv'
)

boundaries = pd.read_csv(
    MAIN / 'statistical_revalidation_boundaries.csv'
)

learning = pd.read_csv(
    ANALYSES / 'final_local_learning_curves.csv'
)

gains = pd.read_csv(
    ANALYSES / 'final_secondary_transfer_gains.csv'
)

heterogeneity = pd.read_csv(
    ANALYSES / 'final_project_model_heterogeneity.csv'
)

compatibility = pd.concat([
    pd.read_csv(
        ANALYSES / 'project_compatibility_summary.csv'
    ),
    pd.read_csv(
        ANALYSES / 'neo_project_compatibility_summary.csv'
    )
], ignore_index=True)

correlations = pd.read_csv(
    ANALYSES / 'final_compatibility_correlations.csv'
)

recent = pd.read_csv(
    ALIGN / 'recent_revalidation_summary.csv'
)

rolling = pd.read_csv(
    ALIGN / 'rolling_revalidation_summary.csv'
)

rolling_boundaries = pd.read_csv(
    ALIGN / 'rolling_revalidation_boundaries.csv'
)

seeds = pd.read_csv(
    FROZEN / 'seed_transfer_gains_float64.csv'
)

seed_summary = pd.read_csv(
    FROZEN / 'seed_sensitivity_summary_float64.csv'
)

assert len(stats) == 240
assert len(boundaries) == 48
assert len(learning) == 60
assert len(gains) == 2160
assert len(heterogeneity) == 108
assert len(compatibility) == 18
assert len(recent) == 80
assert len(rolling) == 160
assert len(seeds) == 48

print("\nCanonical analysis files: LOADED")

# ==========================================
# 3. F1: EXPERIMENTAL DESIGN
# ==========================================

fig, ax = plt.subplots(figsize=(10, 4.2))

ax.set_xlim(0, 12)
ax.set_ylim(0, 6)
ax.axis('off')

# Schematic timeline, not proportional to time.

ax.annotate(
    '', xy=(11.8, 0.65), xytext=(0.7, 0.65),
    arrowprops={'arrowstyle': '->', 'lw': 1.2}
)

ax.text(11.7, 0.25, 'Time', ha='right')

ax.axvline(
    8.0, ymin=0.12, ymax=0.9,
    color='black', linestyle='--', linewidth=1.1
)

ax.text(
    8.0, 5.65, 'Fixed prediction cutoff',
    ha='center', fontweight='bold'
)

def timeline_block(x, y, w, label, color):

    ax.add_patch(Rectangle(
        (x, y), w, 0.75,
        facecolor=color, alpha=0.22,
        edgecolor=color
    ))

    ax.text(
        x+w/2, y+0.375,
        label, ha='center', va='center',
        fontsize=9
    )

timeline_block(
    0.8, 4.1, 7.2,
    'Eligible external source records before cutoff',
    '#0072B2'
)

timeline_block(
    2.0, 2.9, 2.2,
    'First n local labels',
    '#009E73'
)

timeline_block(
    4.2, 2.9, 3.8,
    'Remaining pre-test history',
    '#888888'
)

timeline_block(
    8.0, 2.9, 3.5,
    'Fixed future test block',
    '#D55E00'
)

ax.text(
    0.8, 5.0,
    'Source projects',
    fontweight='bold'
)

ax.text(
    0.8, 3.8,
    'Target project',
    fontweight='bold'
)

ax.text(
    0.8, 1.8,
    'SO: external source only'
)

ax.text(
    0.8, 1.35,
    'LO: first n local labels only'
)

ax.text(
    6.2, 1.8,
    'MIX: source + local history'
)

ax.text(
    6.2, 1.35,
    'MIX-BAL: balanced source/local weights'
)

ax.text(
    6.0, -0.1,
    'Schematic; all regimes evaluated on the same future test block.',
    ha='center', fontsize=8
)

save_figure(fig, 'F1_experimental_design')

# ==========================================
# 4. F2: PROJECT-LEVEL TRANSFER CURVES
# ==========================================

for dataset in DATASETS:

    block = gains.loc[
        gains['dataset'].eq(dataset) &
        gains['source_budget'].eq('fixed') &
        gains['regime'].eq('MIX-BAL')
    ]

    projects = sorted(block['project_id'].unique())

    palette = plt.get_cmap('tab20')

    fig, axes = plt.subplots(
        2, 3,
        figsize=(10, 6.2),
        constrained_layout=True
    )

    for ax, model in zip(axes.ravel(), MODELS):

        transfer_reference(ax)

        for i, pid in enumerate(projects):

            curve = block.loc[
                block['project_id'].eq(pid) &
                block['model'].eq(model)
            ].sort_values('history_size')

            assert len(curve) == 5

            ax.plot(
                curve['history_size'],
                curve['gain_pct'],
                marker='o',
                markersize=2.5,
                linewidth=1.0,
                alpha=0.85,
                color=palette(i),
                label=str(pid)
            )

        ax.set_title(MODEL_NAMES[model])
        ax.set_ylabel('Relative transfer gain (%)')

        history_axis(ax)

    label_panels(axes)

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc='outside lower center',
        ncol=6,
        title='Target project ID',
        frameon=False
    )

    fig.suptitle(
        f'{dataset}: project-level transfer curves\n'
        'Fixed source budget, MIX-BAL',
        fontsize=12
    )

    save_figure(
        fig,
        f'F2_project_transfer_{dataset.lower()}'
    )

# ==========================================
# 5. F3: AGGREGATE TRANSFER CURVES
#    All budgets and mixed regimes
# ==========================================

for budget in ['fixed', 'all']:

    for regime in ['MIX-BAL', 'MIX']:

        fig, axes = plt.subplots(
            2, 3,
            figsize=(10, 6.4),
            constrained_layout=True
        )

        for ax, model in zip(axes.ravel(), MODELS):

            transfer_reference(ax)

            for dataset in DATASETS:

                curve = stats.loc[
                    stats['dataset'].eq(dataset) &
                    stats['model'].eq(model) &
                    stats['source_budget'].eq(budget) &
                    stats['regime'].eq(regime)
                ].sort_values('history_size')

                assert len(curve) == 5

                x = curve['history_size'].to_numpy()

                y = curve[
                    'candidate_relative_estimate'
                ].to_numpy()

                lower = curve[
                    'candidate_relative_simultaneous_lower'
                ].to_numpy()

                upper = curve[
                    'candidate_relative_simultaneous_upper'
                ].to_numpy()

                ax.fill_between(
                    x, lower, upper,
                    color=COLORS[dataset],
                    alpha=0.13
                )

                ax.plot(
                    x, y,
                    color=COLORS[dataset],
                    marker='o' if dataset == 'TAWOS' else 's',
                    linestyle='-' if dataset == 'TAWOS' else '--',
                    linewidth=1.5,
                    markersize=4,
                    label=dataset
                )

            ax.set_title(MODEL_NAMES[model])
            ax.set_ylabel('Median relative gain (%)')

            history_axis(ax)

        label_panels(axes)

        handles, labels = axes[0, 0].get_legend_handles_labels()

        fig.legend(
            handles, labels,
            loc='outside lower center',
            ncol=2,
            frameon=False
        )

        fig.suptitle(
            f'Transfer benefit: {budget} source budget, {regime}\n'
            'Simultaneous 95% intervals within each curve',
            fontsize=12
        )

        save_figure(
            fig,
            f'F3_aggregate_{budget}_{regime.lower()}'
        )

# ==========================================
# 6. F4: LOCAL LEARNING CURVES
# ==========================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(10, 6.4),
    constrained_layout=True
)

for ax, model in zip(axes.ravel(), MODELS):

    for dataset in DATASETS:

        curve = learning.loc[
            learning['dataset'].eq(dataset) &
            learning['model'].eq(model)
        ].sort_values('history_size')

        x = curve['history_size'].to_numpy()

        ax.fill_between(
            x,
            curve['mae_ci_lower'].to_numpy(),
            curve['mae_ci_upper'].to_numpy(),
            color=COLORS[dataset],
            alpha=0.13
        )

        ax.plot(
            x,
            curve['median_project_mae'],
            color=COLORS[dataset],
            marker='o' if dataset == 'TAWOS' else 's',
            linestyle='-' if dataset == 'TAWOS' else '--',
            markersize=4,
            label=dataset
        )

    ax.set_title(MODEL_NAMES[model])
    ax.set_ylabel('Median project MAE')

    history_axis(ax)

label_panels(axes)

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles, labels,
    loc='outside lower center',
    ncol=2,
    frameon=False
)

fig.suptitle(
    'Project-local learning curves\n'
    'Pointwise 95% hierarchical bootstrap intervals',
    fontsize=12
)

save_figure(fig, 'F4_local_learning_curves')

# ==========================================
# 7. F5: PROJECT-MODEL HETEROGENEITY
# ==========================================

matrix = heterogeneity.pivot(
    index=['dataset', 'project_id'],
    columns='model',
    values='median_gain_pct'
).reindex(columns=MODELS)

assert matrix.shape == (18, 6)

values = matrix.to_numpy()

limit = max(5, np.ceil(np.abs(values).max()/10)*10)

fig, ax = plt.subplots(
    figsize=(8, 8.4),
    constrained_layout=True
)

im = ax.imshow(
    values,
    aspect='auto',
    cmap='RdBu',
    vmin=-limit,
    vmax=limit
)

ax.set_xticks(range(6))

ax.set_xticklabels(
    [MODEL_NAMES[m] for m in MODELS],
    rotation=35, ha='right'
)

ax.set_yticks(range(len(matrix)))

ax.set_yticklabels([
    f'{dataset} {pid}'
    for dataset, pid in matrix.index
])

for i in range(values.shape[0]):

    for j in range(values.shape[1]):

        value = values[i, j]

        ax.text(
            j, i,
            f'{value:.1f}',
            ha='center', va='center',
            fontsize=8,
            color='white' if abs(value) > limit*0.55 else 'black'
        )

fig.colorbar(
    im, ax=ax,
    label='Median relative transfer gain (%)',
    shrink=0.8
)

ax.set_title(
    'Descriptive project-estimator transfer heterogeneity'
)

save_figure(fig, 'F5_project_model_heterogeneity')

# ==========================================
# 8. F6: EXPLORATORY COMPATIBILITY
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(9, 4),
    constrained_layout=True
)

for ax, dataset in zip(axes, DATASETS):

    block = compatibility.loc[
        compatibility['dataset'].eq(dataset)
    ]

    rho = correlations.loc[
        correlations['dataset'].eq(dataset) &
        correlations['transfer_metric'].eq('median_gain_pct'),
        'spearman_rho'
    ].iloc[0]

    transfer_reference(ax)

    ax.scatter(
        block['normalized_distance'],
        block['median_gain_pct'],
        color=COLORS[dataset],
        s=35
    )

    for row in block.itertuples(index=False):

        ax.annotate(
            str(row.project_id),
            (
                row.normalized_distance,
                row.median_gain_pct
            ),
            xytext=(3, 4),
            textcoords='offset points',
            fontsize=7
        )

    ax.set_xlabel('Normalized Wasserstein distance')
    ax.set_ylabel('Median relative gain (%)')

    ax.set_title(
        f'{dataset}: rho = {rho:.3f}, '
        f'projects = {len(block)}'
    )

    ax.margins(x=0.15, y=0.15)

fig.suptitle(
    'Exploratory source-target label compatibility'
)

save_figure(fig, 'F6_source_target_compatibility')

# ==========================================
# 9. F7: ESTABLISHED ROBUSTNESS FINDINGS
# ==========================================

negative = recent.loc[
    recent['aligned_recent_absolute_gain_class']
    .eq('negative')
].sort_values('history_size')

negligible = rolling.loc[
    rolling['aligned_absolute_class']
    .eq('negligible')
].sort_values('history_size')

assert len(negative) == 5
assert len(negligible) == 5

fig, axes = plt.subplots(
    1, 2,
    figsize=(9.5, 4),
    constrained_layout=True
)

transfer_reference(axes[0], margin=0.10)

axes[0].plot(
    negative['history_size'],
    negative['aligned_recent_absolute_gain_estimate'],
    marker='o',
    color='#D55E00'
)

axes[0].fill_between(
    negative['history_size'].to_numpy(),
    negative['aligned_recent_absolute_gain_sim_lower'].to_numpy(),
    negative['aligned_recent_absolute_gain_sim_upper'].to_numpy(),
    color='#D55E00',
    alpha=0.18
)

axes[0].set_title(
    'Recent history: Embedding Ridge\n'
    'TAWOS, fixed, MIX'
)

transfer_reference(axes[1], margin=0.10)

axes[1].plot(
    negligible['history_size'],
    negligible['aligned_absolute_estimate'],
    marker='o',
    color='#0072B2'
)

axes[1].fill_between(
    negligible['history_size'].to_numpy(),
    negligible['aligned_absolute_sim_lower'].to_numpy(),
    negligible['aligned_absolute_sim_upper'].to_numpy(),
    color='#0072B2',
    alpha=0.18
)

axes[1].set_title(
    'Rolling origin: Median\n'
    'TAWOS, all-source, MIX-BAL'
)

for ax in axes:

    history_axis(ax)

    ax.set_ylabel(
        'Median absolute MAE gain (story points)'
    )

label_panels(axes)

fig.suptitle(
    'Non-inconclusive absolute-gain robustness findings'
)

save_figure(fig, 'F7_robustness_findings')

# ==========================================
# 10. F8: NEURAL SEED SENSITIVITY
# ==========================================

seed_summary = seed_summary.sort_values([
    'dataset', 'project_id', 'model', 'history_size'
]).reset_index(drop=True)

fig, ax = plt.subplots(
    figsize=(9, 7.5),
    constrained_layout=True
)

ax.axvspan(
    -5, 5,
    color='grey',
    alpha=0.14
)

ax.axvline(
    0,
    color='black',
    linestyle='--',
    linewidth=0.8
)

labels = []

for i, row in seed_summary.iterrows():

    color = COLORS[row['dataset']]

    ax.hlines(
        i,
        row['minimum_gain_pct'],
        row['maximum_gain_pct'],
        color=color,
        linewidth=1.5
    )

    observations = seeds.loc[
        seeds['dataset'].eq(row['dataset']) &
        seeds['project_id'].eq(row['project_id']) &
        seeds['model'].eq(row['model']) &
        seeds['history_size'].eq(row['history_size'])
    ]

    assert len(observations) == 3

    for seed, marker in [
        (42, 'o'), (43, 's'), (44, '^')
    ]:

        gain = observations.loc[
            observations['seed'].eq(seed),
            'gain_pct'
        ].iloc[0]

        ax.scatter(
            gain, i,
            marker=marker,
            color=color,
            s=26,
            zorder=3,
            label=f'Seed {seed}' if i == 0 else None
        )

    labels.append(
        f"{row['dataset']} {row['project_id']} | "
        f"{MODEL_NAMES[row['model']]} | "
        f"n={row['history_size']}"
    )

ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=8)

ax.invert_yaxis()

ax.set_xlabel('Relative transfer gain (%)')
ax.set_title('SPERT transfer sensitivity across training seeds')
ax.legend(frameon=False, loc='lower right')

save_figure(fig, 'F8_neural_seed_sensitivity')

# ==========================================
# 11. T1: DATASET ELIGIBILITY AND COVERAGE
# ==========================================

dataset_records = []
project_records = []

for dataset, data_file, manifest_file in [
    (
        'TAWOS',
        'tawos_primary_candidate.csv',
        'split_manifest.csv'
    ),
    (
        'NEO',
        'neo_final_dataset.csv',
        'neo_split_manifest.csv'
    )
]:

    data = pd.read_csv(
        ROOT / 'data/processed' / data_file,
        dtype={'issue_id': str},
        low_memory=False
    )

    manifest = pd.read_csv(
        ROOT / 'configs' / manifest_file,
        dtype={'issue_id': str}
    )

    counts = manifest.groupby([
        'target_project', 'role'
    ]).size().unstack(fill_value=0)

    assert counts['source_fixed'].eq(2000).all()

    dataset_records.append({
        'dataset': dataset,
        'audited_cohort_records': len(data),
        'audited_cohort_projects': data['project_id'].nunique(),
        'eligible_target_projects': len(counts),
        'held_out_test_records': counts['test'].sum(),
        'minimum_local_history': counts['local'].min(),
        'maximum_local_history': counts['local'].max(),
        'minimum_test_size': counts['test'].min(),
        'maximum_test_size': counts['test'].max(),
        'minimum_all_source_size': counts['source_all'].min(),
        'maximum_all_source_size': counts['source_all'].max(),
        'fixed_source_budget': 2000
    })

    counts = counts.reset_index()

    counts.insert(0, 'dataset', dataset)

    project_records.append(counts)

dataset_table = pd.DataFrame(dataset_records)

save_table(
    dataset_table,
    'T1_dataset_eligibility'
)

save_table(
    pd.concat(project_records, ignore_index=True),
    'S1_project_split_sizes'
)

# ==========================================
# 12. T2: EXPERIMENTAL INVENTORY
# ==========================================

inventory = pd.read_csv(
    FROZEN / 'final_prediction_audit.csv'
)

save_table(inventory, 'T2_experimental_inventory')

# ==========================================
# 13. T3: LOCAL LEARNING
# ==========================================

save_table(
    learning,
    'T3_local_learning_results'
)

# ==========================================
# 14. T4: MAIN TRANSFER RESULTS
# ==========================================

main_columns = [
    'dataset', 'model', 'source_budget',
    'regime', 'history_size'
]

for metric in ['relative', 'absolute']:

    for field in [
        'estimate',
        'pointwise_lower',
        'pointwise_upper',
        'simultaneous_lower',
        'simultaneous_upper',
        'pointwise_class',
        'simultaneous_class',
        'envelope_class'
    ]:

        main_columns.append(
            f'candidate_{metric}_{field}'
        )

save_table(
    stats[main_columns],
    'T4_main_transfer_results'
)

# ==========================================
# 15. T5: TRANSFER BOUNDARY TAXONOMY
# ==========================================

taxonomy_records = []

for dataset in DATASETS:

    for metric in ['relative', 'absolute']:

        states = boundaries.loc[
            boundaries['dataset'].eq(dataset),
            f'candidate_{metric}_envelope_boundary'
        ]

        for state, count in states.value_counts().items():

            taxonomy_records.append({
                'analysis': 'fixed_anchor_main',
                'dataset': dataset,
                'source_budget': 'combined',
                'metric': metric,
                'boundary_status': state,
                'curves': count
            })

        for budget in ['all', 'fixed']:

            states = rolling_boundaries.loc[
                rolling_boundaries['dataset'].eq(dataset) &
                rolling_boundaries['source_budget'].eq(budget),
                f'aligned_{metric}_boundary'
            ]

            for state, count in states.value_counts().items():

                taxonomy_records.append({
                    'analysis': 'rolling_origin',
                    'dataset': dataset,
                    'source_budget': budget,
                    'metric': metric,
                    'boundary_status': state,
                    'curves': count
                })

taxonomy = pd.DataFrame(taxonomy_records)

assert taxonomy['curves'].sum() == 160

save_table(
    taxonomy,
    'T5_transfer_boundary_taxonomy'
)

# ==========================================
# 16. T6: ENDPOINT TRANSFER CONTRASTS
# ==========================================

endpoint_records = []

for dataset, prefix in [
    ('TAWOS', ''),
    ('NEO', 'neo_')
]:

    with np.load(
        MAIN / f'{prefix}revalidation_bootstrap_samples.npz',
        allow_pickle=False
    ) as cache:

        samples = cache['samples']
        conditions = cache['conditions']

    assert samples.shape == (10000, 2, 2, 120)

    condition_index = {
        (m, budget, regime, int(n)): i
        for i, (m, budget, regime, n)
        in enumerate(conditions)
    }

    for model in MODELS:

        for budget in ['all', 'fixed']:

            for regime in ['MIX', 'MIX-BAL']:

                i = condition_index[
                    (model, budget, regime, 10)
                ]

                j = condition_index[
                    (model, budget, regime, 200)
                ]

                curve = stats.loc[
                    stats['dataset'].eq(dataset) &
                    stats['model'].eq(model) &
                    stats['source_budget'].eq(budget) &
                    stats['regime'].eq(regime)
                ].set_index('history_size')

                for k, metric in enumerate([
                    'relative', 'absolute'
                ]):

                    contrast = (
                        samples[:, 1, k, j] -
                        samples[:, 1, k, i]
                    )

                    assert np.isfinite(contrast).all()

                    lower, upper = np.percentile(
                        contrast, [2.5, 97.5]
                    )

                    column = f'candidate_{metric}_estimate'

                    estimate = (
                        curve.loc[200, column] -
                        curve.loc[10, column]
                    )

                    endpoint_records.append({
                        'dataset': dataset,
                        'model': model,
                        'source_budget': budget,
                        'regime': regime,
                        'metric': metric,
                        'gain_n10': curve.loc[10, column],
                        'gain_n200': curve.loc[200, column],
                        'endpoint_change': estimate,
                        'ci_lower': lower,
                        'ci_upper': upper,
                        'excludes_zero': bool(
                            lower > 0 or upper < 0
                        )
                    })

endpoints = pd.DataFrame(endpoint_records)

assert len(endpoints) == 96

save_table(
    endpoints,
    'T6_endpoint_transfer_contrasts'
)

# ==========================================
# 17. REMAINING PUBLICATION TABLES
# ==========================================

table_sources = {
    'T7_project_heterogeneity':
        ANALYSES / 'final_project_heterogeneity.csv',

    'T8_cross_dataset_agreement':
        FROZEN / 'cross_dataset_model_summary.csv',

    'T9_secondary_metric_agreement':
        ANALYSES / 'final_metric_model_agreement.csv',

    'T10_compatibility_correlations':
        ANALYSES / 'final_compatibility_correlations.csv',

    'T11_neural_seed_sensitivity':
        FROZEN / 'seed_sensitivity_summary_float64.csv',

    'T12_baseline_repeatability':
        MAIN / 'repeatability_audit.csv',

    'S2_recent_history_results':
        ALIGN / 'recent_revalidation_summary.csv',

    'S3_rolling_origin_results':
        ALIGN / 'rolling_revalidation_summary.csv',

    'S4_secondary_metrics':
        ANALYSES / 'final_secondary_metrics.csv',

    'S5_project_model_heterogeneity':
        ANALYSES / 'final_project_model_heterogeneity.csv',

    'S6_project_influence':
        ANALYSES / 'final_project_influence.csv',

    'S7_rolling_source_only':
        ALIGN / 'rolling_source_only_comparison.csv',

    'S8_neural_seed42_reproduction':
        MAIN / 'spert_seed_sensitivity'
        / '7b9805e7a198cfe5'
        / 'seed42_reproduction_audit.csv'
}

for name, source in table_sources.items():

    save_table(
        pd.read_csv(source),
        name
    )

# ==========================================
# 18. PUBLICATION OUTPUT MANIFEST
# ==========================================

output_records = []

for name in created_figures:

    for extension in ['pdf', 'png']:

        path = FIGURES / f'{name}.{extension}'

        output_records.append({
            'type': 'figure',
            'relative_path': str(path.relative_to(ROOT)),
            'bytes': path.stat().st_size,
            'sha256': sha256(path)
        })

for name in created_tables:

    path = TABLES / f'{name}.csv'

    output_records.append({
        'type': 'table',
        'relative_path': str(path.relative_to(ROOT)),
        'bytes': path.stat().st_size,
        'sha256': sha256(path)
    })

output_manifest = pd.DataFrame(output_records)

assert output_manifest['relative_path'].is_unique

assert len(created_figures) == 12
assert len(created_tables) == 20

output_manifest.to_csv(
    FROZEN / 'publication_output_manifest.csv',
    index=False
)

# ==========================================
# 19. FINAL VALIDATION
# ==========================================

print("\n=== DATASET ELIGIBILITY SUMMARY ===\n")

print(dataset_table.to_string(index=False))

print("\n=== TRANSFER BOUNDARY TAXONOMY ===\n")

print(taxonomy.to_string(index=False))

print("\n=== ENDPOINT CONTRASTS EXCLUDING ZERO ===\n")

print(
    endpoints.groupby([
        'dataset', 'metric'
    ])['excludes_zero'].sum().to_string()
)

print("\n=== FINAL PUBLICATION OUTPUT VALIDATION ===\n")

print("Frozen input artifacts verified:", len(registry))
print("Distinct figures:", len(created_figures))
print("Vector PDF files:", len(created_figures))
print("600 DPI PNG files:", len(created_figures))
print("Publication tables:", len(created_tables))
print("Output manifest records:", len(output_manifest))
print("Models retrained: 0")
print("Frozen experimental results modified: NO")

print("\nFigure directory:", FIGURES)
print("Table directory:", TABLES)

print("\nPUBLICATION FIGURE AND TABLE GENERATION: COMPLETED")