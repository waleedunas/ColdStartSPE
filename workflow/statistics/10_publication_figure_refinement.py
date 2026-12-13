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
import shutil

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

from pathlib import Path
from matplotlib.patches import Rectangle
from matplotlib.colors import SymLogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
from matplotlib.transforms import Bbox

from PIL import Image, ImageOps, ImageDraw, ImageFont
from matplotlib import font_manager
from IPython.display import display




ROOT = Path(str(_REPLICATION_ROOT))
RESULTS = ROOT / 'results'
FROZEN = RESULTS / 'frozen_publication'
MAIN = RESULTS / 'controlled_regeneration/caf0ffcdc4cf72d8'
ANALYSES = MAIN / 'final_analyses'

FIGURES = ROOT / 'figures/publication'
REVIEW = ROOT / 'publication_review'
STAGING = REVIEW / 'refined_figures_staging'

REVIEW.mkdir(parents=True, exist_ok=True)
STAGING.mkdir(parents=True, exist_ok=True)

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

COLORS = {
    'TAWOS': '#0072B2',
    'NEO': '#D55E00'
}

mpl.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.facecolor': 'white'
})

REPLACEMENTS = [
    'F1_experimental_design',
    'F5_project_model_heterogeneity',
    'F6_source_target_compatibility',
    'F8_neural_seed_sensitivity'
]

print("=== PUBLICATION FIGURE REFINEMENT ===")

# ==========================================
# 1. VERIFY FROZEN RESULTS
# ==========================================

def sha256(path):

    digest = hashlib.sha256()

    with open(path, 'rb') as f:
        for block in iter(
            lambda: f.read(1024**2), b''
        ):
            digest.update(block)

    return digest.hexdigest()


freeze = json.loads(
    (FROZEN / 'publication_freeze.json').read_text()
)

registry_path = FROZEN / 'canonical_artifact_registry.csv'

assert sha256(registry_path) == freeze['registry_sha256']

registry = pd.read_csv(registry_path)

manifest_path = FROZEN / 'publication_output_manifest.csv'
manifest = pd.read_csv(manifest_path)

assert len(registry) == 78
assert len(manifest) == 44

for frame in [registry, manifest]:

    assert frame['relative_path'].is_unique

    for row in frame.itertuples(index=False):

        path = ROOT / row.relative_path

        assert path.is_file(), f"Missing: {path}"
        assert path.stat().st_size == row.bytes
        assert sha256(path) == row.sha256

print("Frozen artifacts verified:", len(registry))
print("Publication artifacts verified:", len(manifest))

original_manifest = manifest.copy()

# ==========================================
# 2. BACKUP ORIGINAL FIGURES
# ==========================================

backup_id = sha256(manifest_path)[:16]

BACKUP = REVIEW / 'figure_backups' / backup_id
BACKUP.mkdir(parents=True, exist_ok=True)

for name in REPLACEMENTS:

    for extension in ['pdf', 'png']:

        source = FIGURES / f'{name}.{extension}'
        destination = BACKUP / source.name

        if not destination.exists():
            shutil.copy2(source, destination)

        assert sha256(source) == sha256(destination)

for path in [
    manifest_path,
    REVIEW / 'figure_technical_audit.csv',
    REVIEW / 'quality_assurance_report.json'
]:

    if path.exists():

        destination = BACKUP / path.name

        if not destination.exists():
            shutil.copy2(path, destination)

print("Original figure files backed up:", 8)
print("Backup directory:", BACKUP)


def save_refined(fig, name):

    assert name in REPLACEMENTS

    pdf = STAGING / f'{name}.pdf'
    png = STAGING / f'{name}.png'

    fig.savefig(
        pdf,
        bbox_inches='tight',
        pad_inches=0.15
    )

    fig.savefig(
        png,
        dpi=600,
        bbox_inches='tight',
        pad_inches=0.15
    )

    plt.close(fig)

    with Image.open(png) as image:

        assert min(image.info['dpi']) >= 599
        image.verify()

    with open(pdf, 'rb') as f:
        assert f.read(5) == b'%PDF-'

    print("Refined figure generated:", name)


# ==========================================
# 3. F1: REFINED EXPERIMENTAL DESIGN
# ==========================================

fig, ax = plt.subplots(figsize=(10, 4.8))

ax.set_xlim(0, 12)
ax.set_ylim(0, 7)
ax.axis('off')

cutoff = 8.0

# Prediction cutoff restricted to the timeline.

ax.plot(
    [cutoff, cutoff],
    [3.0, 6.15],
    color='#333333',
    linestyle='--',
    linewidth=1.3
)

ax.text(
    cutoff, 6.45,
    'Fixed prediction cutoff',
    ha='center',
    fontweight='bold'
)


def timeline_block(x, y, width, label, color):

    ax.add_patch(Rectangle(
        (x, y),
        width,
        0.8,
        facecolor=color,
        edgecolor=color,
        linewidth=0.8,
        alpha=0.25
    ))

    ax.text(
        x + width/2,
        y + 0.4,
        label,
        ha='center',
        va='center',
        fontsize=10
    )


ax.text(
    0.6, 5.9,
    'External source projects',
    fontweight='bold'
)

timeline_block(
    0.6, 4.9, 7.4,
    'Eligible source records before cutoff',
    '#0072B2'
)

ax.text(
    0.6, 4.45,
    'Target project',
    fontweight='bold'
)

timeline_block(
    1.3, 3.4, 2.5,
    'First n local labels',
    '#009E73'
)

timeline_block(
    3.8, 3.4, 4.2,
    'Remaining pre-test history',
    '#999999'
)

timeline_block(
    8.0, 3.4, 3.5,
    'Fixed future test block',
    '#D55E00'
)

# Timeline.

ax.annotate(
    '',
    xy=(11.7, 2.85),
    xytext=(0.6, 2.85),
    arrowprops={
        'arrowstyle': '->',
        'lw': 1.3
    }
)

ax.text(
    11.7, 2.55,
    'Time',
    ha='right'
)

# Regime descriptions: separate from cutoff line.

ax.text(
    0.6, 2.1,
    'SO — Source only',
    fontweight='bold'
)

ax.text(
    0.6, 1.72,
    'External records; n = 0',
    fontsize=9
)

ax.text(
    0.6, 1.15,
    'LO — Local only',
    fontweight='bold'
)

ax.text(
    0.6, 0.77,
    'First n local labels',
    fontsize=9
)

ax.text(
    6.0, 2.1,
    'MIX — Unweighted mixture',
    fontweight='bold'
)

ax.text(
    6.0, 1.72,
    'Source and local records weighted equally per record',
    fontsize=9
)

ax.text(
    6.0, 1.15,
    'MIX-BAL — Balanced mixture',
    fontweight='bold'
)

ax.text(
    6.0, 0.77,
    '50% local weight; 50% shared equally across source projects',
    fontsize=9
)

ax.text(
    6.0, 0.1,
    'Schematic, not to scale. All regimes use the same future test block.',
    ha='center',
    fontsize=9,
    color='#444444'
)

save_refined(
    fig,
    'F1_experimental_design'
)

# ==========================================
# 4. F5: REFINED HETEROGENEITY HEATMAP
# ==========================================

heterogeneity = pd.read_csv(
    ANALYSES / 'final_project_model_heterogeneity.csv'
)

assert len(heterogeneity) == 108

matrix = heterogeneity.pivot(
    index=['dataset', 'project_id'],
    columns='model',
    values='median_gain_pct'
).reindex(columns=MODELS)

ordered_index = [
    (dataset, pid)
    for dataset in ['TAWOS', 'NEO']
    for pid in sorted(
        heterogeneity.loc[
            heterogeneity['dataset'].eq(dataset),
            'project_id'
        ].unique()
    )
]

matrix = matrix.reindex(ordered_index)

assert matrix.shape == (18, 6)

values = matrix.to_numpy(float)

assert np.isfinite(values).all()

limit = np.ceil(
    np.abs(values).max() / 50
) * 50

# Symmetric logarithmic colour mapping:
# maintains zero as neutral and improves visibility
# near the practical transfer margin.

norm = SymLogNorm(
    linthresh=10,
    linscale=1,
    vmin=-limit,
    vmax=limit,
    base=10
)

cmap = plt.get_cmap('RdBu')

fig, ax = plt.subplots(
    figsize=(9, 9.4),
    constrained_layout=True
)

im = ax.imshow(
    values,
    aspect='auto',
    cmap=cmap,
    norm=norm
)

ax.set_xticks(range(6))

ax.set_xticklabels(
    [
        'Median',
        'TF-IDF\nRidge',
        'TF-IDF\nSVR',
        'Embedding\nRidge',
        'SPERT\nStage 1',
        'SPERT\nPPO'
    ],
    fontsize=10
)

ax.set_yticks(range(len(matrix)))

ax.set_yticklabels([
    f'{dataset} {pid}'
    for dataset, pid in matrix.index
])

# Cell boundaries.

ax.set_xticks(
    np.arange(-0.5, 6, 1),
    minor=True
)

ax.set_yticks(
    np.arange(-0.5, len(matrix), 1),
    minor=True
)

ax.grid(
    which='minor',
    color='white',
    linewidth=0.6
)

ax.tick_params(
    which='minor',
    bottom=False,
    left=False
)

# Annotate every original value.

for i in range(values.shape[0]):

    for j in range(values.shape[1]):

        value = values[i, j]

        red, green, blue, _ = cmap(norm(value))

        luminance = (
            0.2126 * red +
            0.7152 * green +
            0.0722 * blue
        )

        ax.text(
            j, i,
            f'{value:.1f}',
            ha='center',
            va='center',
            fontsize=9,
            color=(
                'white'
                if luminance < 0.45
                else '#111111'
            )
        )

# Dataset separator.

ax.axhline(
    11.5,
    color='#333333',
    linewidth=2
)

ticks = [
    -200, -100, -50, -10,
    0,
    10, 50, 100, 200
]

ticks = [
    tick for tick in ticks
    if abs(tick) <= limit
]

colorbar = fig.colorbar(
    im,
    ax=ax,
    shrink=0.85,
    pad=0.025
)

colorbar.set_ticks(ticks)
colorbar.set_ticklabels(
    [str(tick) for tick in ticks]
)

colorbar.set_label(
    'Median relative transfer gain (%)\n'
    'Symmetric logarithmic colour scale'
)

ax.set_title(
    'Project-estimator transfer heterogeneity\n'
    'Median gain across history sizes, budgets and mixed regimes',
    pad=15
)

save_refined(
    fig,
    'F5_project_model_heterogeneity'
)

# ==========================================
# 5. F6: REFINED COMPATIBILITY FIGURE
# ==========================================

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

assert len(compatibility) == 18

fig, axes = plt.subplots(
    1, 2,
    figsize=(11.5, 5.2)
)

fig.subplots_adjust(
    left=0.08,
    right=0.97,
    bottom=0.16,
    top=0.80,
    wspace=0.30
)

for ax, dataset in zip(
    axes,
    ['TAWOS', 'NEO']
):

    block = compatibility.loc[
        compatibility['dataset'].eq(dataset)
    ].sort_values('project_id')

    rho = correlations.loc[
        correlations['dataset'].eq(dataset) &
        correlations['transfer_metric'].eq('median_gain_pct'),
        'spearman_rho'
    ].iloc[0]

    ax.axhspan(
        -5, 5,
        color='#999999',
        alpha=0.12
    )

    ax.axhline(
        0,
        color='#444444',
        linestyle='--',
        linewidth=0.9
    )

    ax.scatter(
        block['normalized_distance'],
        block['median_gain_pct'],
        color=COLORS[dataset],
        edgecolor='white',
        linewidth=0.6,
        s=48,
        zorder=3
    )

    ax.set_xlabel(
        'Normalized Wasserstein distance'
    )

    ax.set_ylabel(
        'Median relative transfer gain (%)'
    )

    ax.set_title(
        f'({ "a" if dataset == "TAWOS" else "b" }) '
        f'{dataset}\n'
        f'Spearman ρ = {rho:.3f}; '
        f'{len(block)} projects'
    )

    ax.grid(
        axis='y',
        alpha=0.15
    )

    ax.margins(
        x=0.27,
        y=0.25
    )

fig.suptitle(
    'Exploratory source-target label compatibility',
    fontsize=13,
    fontweight='medium'
)

fig.text(
    0.5, 0.035,
    'Fixed-budget MIX-BAL; one point per target project. '
    'Associations are descriptive. Panel scales differ.',
    ha='center',
    fontsize=9
)

fig.canvas.draw()

# Automatic label placement using display-space
# collision checks and short leader lines.

label_collisions = []

for ax, dataset in zip(
    axes,
    ['TAWOS', 'NEO']
):

    block = compatibility.loc[
        compatibility['dataset'].eq(dataset)
    ].sort_values('project_id')

    renderer = fig.canvas.get_renderer()

    points = ax.transData.transform(
        block[
            ['normalized_distance', 'median_gain_pct']
        ].to_numpy()
    )

    occupied = [
        Bbox.from_bounds(
            x-5, y-5, 10, 10
        )
        for x, y in points
    ]

    bounds = ax.get_window_extent(renderer)

    offsets = [
        (8, 8),
        (8, -10),
        (-8, 8),
        (-8, -10),
        (18, 0),
        (-18, 0),
        (0, 18),
        (0, -18),
        (22, 18),
        (-22, 18),
        (22, -18),
        (-22, -18),
        (36, 8),
        (-36, 8),
        (36, -20),
        (-36, -20),
        (0, 30),
        (0, -30),
        (40, 30),
        (-40, 30)
    ]

    for row in block.itertuples(index=False):

        xy = (
            row.normalized_distance,
            row.median_gain_pct
        )

        accepted = False

        for dx, dy in offsets:

            annotation = ax.annotate(
                str(row.project_id),
                xy,
                xytext=(dx, dy),
                textcoords='offset points',
                ha=(
                    'left' if dx > 0
                    else 'right' if dx < 0
                    else 'center'
                ),
                va='center',
                fontsize=8,
                color='#222222',
                zorder=4
            )

            box = annotation.get_window_extent(
                renderer
            ).expanded(1.08, 1.15)

            inside = (
                bounds.contains(box.x0, box.y0)
                and bounds.contains(box.x1, box.y1)
            )

            overlaps = any(
                box.overlaps(existing)
                for existing in occupied
            )

            annotation.remove()

            if inside and not overlaps:

                ax.annotate(
                    str(row.project_id),
                    xy,
                    xytext=(dx, dy),
                    textcoords='offset points',
                    ha=(
                        'left' if dx > 0
                        else 'right' if dx < 0
                        else 'center'
                    ),
                    va='center',
                    fontsize=8,
                    color='#222222',
                    arrowprops={
                        'arrowstyle': '-',
                        'color': '#777777',
                        'lw': 0.5,
                        'shrinkA': 2,
                        'shrinkB': 4
                    },
                    zorder=4
                )

                occupied.append(box)

                accepted = True
                break

        if not accepted:

            label_collisions.append({
                'dataset': dataset,
                'project_id': int(row.project_id)
            })

            ax.annotate(
                str(row.project_id),
                xy,
                xytext=(8, 8),
                textcoords='offset points',
                fontsize=8
            )

save_refined(
    fig,
    'F6_source_target_compatibility'
)

print(
    "Compatibility labels requiring manual review:",
    len(label_collisions)
)

# ==========================================
# 6. F8: REFINED NEURAL SEED SENSITIVITY
# ==========================================

seeds = pd.read_csv(
    FROZEN / 'seed_transfer_gains_float64.csv'
)

seed_summary = pd.read_csv(
    FROZEN / 'seed_sensitivity_summary_float64.csv'
)

assert len(seeds) == 48
assert len(seed_summary) == 16

seed_summary['dataset_order'] = (
    seed_summary['dataset'].map({
        'TAWOS': 0,
        'NEO': 1
    })
)

seed_summary['model_order'] = (
    seed_summary['model'].map({
        'SPERT_Stage1': 0,
        'SPERT_PPO': 1
    })
)

seed_summary = seed_summary.sort_values([
    'dataset_order',
    'project_id',
    'model_order',
    'history_size'
]).reset_index(drop=True)

fig, ax = plt.subplots(
    figsize=(10, 8.5)
)

fig.subplots_adjust(
    left=0.38,
    right=0.96,
    bottom=0.13,
    top=0.88
)

ax.axvspan(
    -5, 5,
    color='#999999',
    alpha=0.15
)

ax.axvline(
    0,
    color='#333333',
    linestyle='--',
    linewidth=1
)

seed_styles = {
    42: ('o', -0.13),
    43: ('s', 0.00),
    44: ('^', 0.13)
}

labels = []
positions = []

for i, row in seed_summary.iterrows():

    y = i + (0.8 if i >= 8 else 0)

    color = COLORS[row['dataset']]

    positions.append(y)

    if i % 4 in [0, 1]:

        ax.axhspan(
            y-0.48,
            y+0.48,
            color='#999999',
            alpha=0.035,
            zorder=0
        )

    ax.hlines(
        y,
        row['minimum_gain_pct'],
        row['maximum_gain_pct'],
        color=color,
        linewidth=1.5,
        alpha=0.75
    )

    observations = seeds.loc[
        seeds['dataset'].eq(row['dataset']) &
        seeds['project_id'].eq(row['project_id']) &
        seeds['model'].eq(row['model']) &
        seeds['history_size'].eq(row['history_size'])
    ]

    assert len(observations) == 3

    for seed, (marker, offset) in seed_styles.items():

        gain = observations.loc[
            observations['seed'].eq(seed),
            'gain_pct'
        ].iloc[0]

        ax.scatter(
            gain,
            y+offset,
            marker=marker,
            color=color,
            edgecolor='white',
            linewidth=0.45,
            s=42,
            zorder=4
        )

    labels.append(
        f"{row['dataset']} {row['project_id']}  |  "
        f"{MODEL_NAMES[row['model']]}  |  "
        f"n={row['history_size']}"
    )

ax.axhline(
    7.9,
    color='#777777',
    linewidth=1
)

ax.set_yticks(positions)
ax.set_yticklabels(labels, fontsize=9)

ax.invert_yaxis()

ax.set_xlabel(
    'Relative transfer gain (%)'
)

ax.grid(
    axis='x',
    alpha=0.18
)

ax.margins(x=0.08, y=0.04)

legend = [
    Line2D(
        [0], [0],
        marker=marker,
        linestyle='none',
        markerfacecolor='#333333',
        markeredgecolor='#333333',
        markersize=6,
        label=f'Seed {seed}'
    )
    for seed, (marker, _) in seed_styles.items()
]

legend.extend([
    Line2D(
        [0], [0],
        color=COLORS[dataset],
        linewidth=2,
        label=dataset
    )
    for dataset in ['TAWOS', 'NEO']
])

ax.legend(
    handles=legend,
    loc='upper center',
    bbox_to_anchor=(0.5, -0.10),
    ncol=5,
    frameon=False,
    fontsize=8
)

fig.suptitle(
    'SPERT transfer sensitivity across training seeds',
    fontsize=13
)

fig.text(
    0.67, 0.925,
    'Fixed-budget MIX-BAL versus local-only training',
    ha='center',
    fontsize=10
)

fig.text(
    0.5, 0.015,
    'Horizontal lines show observed seed ranges, not confidence intervals. '
    'Vertical marker offsets improve visibility.',
    ha='center',
    fontsize=8
)

save_refined(
    fig,
    'F8_neural_seed_sensitivity'
)

# ==========================================
# 7. REPLACE FIGURES AND UPDATE MANIFEST
# ==========================================

# Verify all staged outputs before replacing any.

for name in REPLACEMENTS:

    for extension in ['pdf', 'png']:

        path = STAGING / f'{name}.{extension}'

        assert path.is_file()
        assert path.stat().st_size > 0

updated_paths = []

for name in REPLACEMENTS:

    for extension in ['pdf', 'png']:

        source = STAGING / f'{name}.{extension}'
        destination = FIGURES / source.name

        relative = str(
            destination.relative_to(ROOT)
        )

        mask = manifest['relative_path'].eq(relative)

        assert mask.sum() == 1

        temporary = destination.with_suffix(
            destination.suffix + '.tmp'
        )

        shutil.copy2(source, temporary)

        temporary.replace(destination)

        manifest.loc[
            mask, 'bytes'
        ] = destination.stat().st_size

        manifest.loc[
            mask, 'sha256'
        ] = sha256(destination)

        updated_paths.append(relative)

assert len(updated_paths) == 8
assert len(manifest) == 44

# Ensure unrelated files have not changed.

unchanged = ~manifest['relative_path'].isin(
    updated_paths
)

assert manifest.loc[
    unchanged
].equals(
    original_manifest.loc[unchanged]
)

temporary_manifest = manifest_path.with_suffix('.tmp')

manifest.to_csv(
    temporary_manifest,
    index=False
)

temporary_manifest.replace(manifest_path)

print("\nPublication manifest: UPDATED")

# ==========================================
# 8. REPEAT TECHNICAL QUALITY ASSURANCE
# ==========================================

figure_records = []

for row in manifest.itertuples(index=False):

    path = ROOT / row.relative_path

    assert path.is_file()
    assert path.stat().st_size == row.bytes
    assert sha256(path) == row.sha256

    if path.suffix == '.png':

        with Image.open(path) as image:

            width, height = image.size
            dpi = image.info.get('dpi', (0, 0))

            assert min(dpi) >= 599

            image.verify()

        with open(
            path.with_suffix('.pdf'), 'rb'
        ) as f:

            assert f.read(5) == b'%PDF-'

        figure_records.append({
            'figure': path.stem,
            'width_pixels': width,
            'height_pixels': height,
            'dpi_x': dpi[0],
            'dpi_y': dpi[1],
            'png_readable': True,
            'pdf_signature_valid': True
        })

figure_audit = pd.DataFrame(
    figure_records
).sort_values('figure')

assert len(figure_audit) == 12

figure_audit.to_csv(
    REVIEW / 'figure_technical_audit.csv',
    index=False
)

# Reverify frozen results.

assert sha256(registry_path) == freeze['registry_sha256']

for row in registry.itertuples(index=False):

    assert sha256(
        ROOT / row.relative_path
    ) == row.sha256

# ==========================================
# 9. CREATE NEW VISUAL REVIEW SHEETS
# ==========================================

font_path = font_manager.findfont(
    'DejaVu Sans'
)

title_font = ImageFont.truetype(
    font_path, 30
)

label_font = ImageFont.truetype(
    font_path, 23
)

review_paths = []

for i in range(0, 4, 2):

    selected = REPLACEMENTS[i:i+2]

    sheet = Image.new(
        'RGB',
        (1900, 2600),
        'white'
    )

    draw = ImageDraw.Draw(sheet)

    draw.text(
        (30, 25),
        f'Cold-Start SPE | Refined Figures {i//2+1}/2',
        font=title_font,
        fill='black'
    )

    for j, name in enumerate(selected):

        y = 80 + j*1250

        draw.text(
            (30, y+15),
            name,
            font=label_font,
            fill='black'
        )

        with Image.open(
            FIGURES / f'{name}.png'
        ) as original:

            thumbnail = ImageOps.contain(
                original.convert('RGB'),
                (1820, 1170),
                method=Image.Resampling.LANCZOS
            )

        sheet.paste(
            thumbnail,
            (
                (1900-thumbnail.width)//2,
                y+65+(1170-thumbnail.height)//2
            )
        )

    output = (
        REVIEW /
        f'refined_figure_review_{i//2+1}.png'
    )

    sheet.save(output)

    review_paths.append(output)

    print("\nReview sheet saved:", output.name)

    display(
        ImageOps.contain(
            sheet,
            (1500, 1800)
        )
    )

# ==========================================
# 10. SAVE REFINEMENT AUDIT
# ==========================================

report = {
    'refined_figures': REPLACEMENTS,
    'replaced_files': updated_paths,
    'backup_directory': str(
        BACKUP.relative_to(ROOT)
    ),
    'frozen_artifacts_verified': len(registry),
    'publication_artifacts_verified': len(manifest),
    'total_figures': len(figure_audit),
    'refined_figure_count': len(REPLACEMENTS),
    'unchanged_figure_count': 8,
    'publication_tables_modified': 0,
    'compatibility_labels_requiring_review':
        label_collisions,
    'heatmap_colour_scale':
        'symmetric logarithmic, linthresh=10',
    'scientific_values_modified': False,
    'frozen_results_modified': False,
    'models_retrained': 0,
    'visual_review_pending': True,
    'manifest_sha256': sha256(manifest_path)
}

(REVIEW / 'figure_refinement_report.json').write_text(
    json.dumps(report, indent=2)
)

qa_path = REVIEW / 'quality_assurance_report.json'

qa_report = json.loads(
    qa_path.read_text()
) if qa_path.exists() else {}

qa_report.update({
    'frozen_artifacts_verified': len(registry),
    'publication_artifacts_verified': len(manifest),
    'figures_technically_verified': len(figure_audit),
    'refined_figures': REPLACEMENTS,
    'refined_review_sheets': len(review_paths),
    'visual_review_pending': True,
    'publication_manifest_sha256': sha256(manifest_path)
})

qa_path.write_text(
    json.dumps(qa_report, indent=2)
)

# ==========================================
# 11. FINAL REPORT
# ==========================================

print("\n=== FINAL FIGURE REFINEMENT VALIDATION ===\n")

print(
    figure_audit.to_string(index=False)
)

print("\nFrozen artifacts verified:", len(registry))
print("Publication artifacts verified:", len(manifest))
print("Total publication figures:", len(figure_audit))
print("Refined figures:", len(REPLACEMENTS))
print("Unchanged figures:", 8)
print("Replacement PDF files:", 4)
print("Replacement PNG files:", 4)
print("Original figure files backed up:", 8)
print("New visual review sheets:", len(review_paths))

print(
    "Labels requiring manual review:",
    len(label_collisions)
)

print("Publication tables modified: 0")
print("Frozen results modified: NO")
print("Scientific values modified: NO")
print("Models retrained: 0")
print("Publication manifest updated: YES")

print("\nFigure directory:", FIGURES)
print("Review directory:", REVIEW)
print("Backup directory:", BACKUP)

print("\nPUBLICATION FIGURE REFINEMENT: COMPLETED")