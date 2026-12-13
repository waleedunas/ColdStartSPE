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


import pandas as pd
import numpy as np
import json
import gc

from pathlib import Path
from itertools import product

from threadpoolctl import threadpool_limits



ROOT = Path(str(_REPLICATION_ROOT))
RESULTS = ROOT / 'results'
AUDITS = ROOT / 'audits'

MAIN = (
    RESULTS / 'controlled_regeneration'
    / 'd972ea3873dd5c2a'
)

ALIGN = (
    MAIN / 'robustness_alignment'
    / '715588fc6cdaf2fa'
)

SEED = 42
B = 10000
HISTORY = [10, 25, 50, 100, 200]

MODELS = sorted([
    'Median',
    'TFIDF_Ridge',
    'TFIDF_SVR',
    'Embedding_Ridge'
])

REGIMES = ['MIX', 'MIX-BAL']

KEYS = [
    'project_id', 'model', 'history_size',
    'regime', 'source_budget'
]

PRED_KEYS = KEYS + ['issue_id']

CONDITIONS = sorted(product(
    MODELS, REGIMES, HISTORY
))

C = len(CONDITIONS)

assert C == 40

print("=== FINAL ROBUSTNESS REVALIDATION ===")
print("Main run:", MAIN.name)
print("Alignment run:", ALIGN.name)

# ==========================================
# 1. STATISTICAL UTILITIES
# ==========================================

def atomic_save(frame, path):

    tmp = path.with_suffix('.tmp')
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def classify(lower, upper, margin):

    if not np.isfinite([lower, upper]).all():
        return 'inconclusive'

    if lower > margin:
        return 'positive'

    if upper < -margin:
        return 'negative'

    if lower >= -margin and upper <= margin:
        return 'negligible'

    return 'inconclusive'


def change_class(lower, upper):

    if not np.isfinite([lower, upper]).all():
        return 'inconclusive'

    if lower > 0:
        return 'increased'

    if upper < 0:
        return 'decreased'

    return 'inconclusive'


def boundary_status(states):

    states = list(states)

    if 'descriptive_only' in states:
        return 'descriptive_only'

    if all(s == 'positive' for s in states):
        return 'always_positive'

    if all(
        s in ['negative', 'negligible']
        for s in states
    ):
        return 'never_positive'

    for i in range(1, len(states) - 1):

        if (
            states[i - 1] == 'positive'
            and all(
                s in ['negative', 'negligible']
                for s in states[i:]
            )
        ):
            return 'crossover'

    if 'inconclusive' in states:
        return 'unresolved'

    return 'nonmonotonic'


def intervals(samples, point, margin, descriptive=False):

    records = []

    for i in range(len(point)):

        valid = np.isfinite(samples[:, i])

        lower = upper = np.nan
        sim_lower = sim_upper = np.nan

        start = (i // 5) * 5
        idx = np.arange(start, start + 5)

        curve_valid = np.isfinite(
            samples[:, idx]
        ).all(axis=1)

        if valid.sum() == B:

            lower, upper = np.percentile(
                samples[:, i], [2.5, 97.5]
            )

        if (
            curve_valid.sum() == B
            and np.isfinite(point[idx]).all()
        ):

            radius = np.percentile(
                np.max(
                    np.abs(
                        samples[:, idx] - point[idx]
                    ),
                    axis=1
                ),
                95
            )

            sim_lower = point[i] - radius
            sim_upper = point[i] + radius

        if descriptive:

            classification = 'descriptive_only'

        elif margin is None:

            classification = change_class(
                sim_lower, sim_upper
            )

        else:

            classification = classify(
                sim_lower, sim_upper, margin
            )

        records.append({
            'estimate': point[i],
            'ci_lower': lower,
            'ci_upper': upper,
            'sim_lower': sim_lower,
            'sim_upper': sim_upper,
            'valid_repetitions': valid.sum(),
            'valid_curve_repetitions': curve_valid.sum(),
            'class': classification
        })

    return pd.DataFrame(records)


def read_predictions(path):

    frame = pd.read_csv(
        path,
        dtype={'issue_id': str},
        usecols=PRED_KEYS + [
            'actual', 'predicted'
        ]
    )

    assert not frame.duplicated(PRED_KEYS).any()

    return frame


def select_recent_conditions(frame):

    return frame.loc[
        frame['model'].isin(MODELS) &
        frame['history_size'].isin(HISTORY) &
        (
            frame['regime'].eq('LO') |
            (
                frame['regime'].isin(REGIMES) &
                frame['source_budget'].eq('fixed')
            )
        )
    ].copy()


# ==========================================
# 2. LOAD ALIGNED PREDICTIONS
# ==========================================

aligned_recent = pd.read_csv(
    ALIGN / 'recent_predictions.csv',
    dtype={'issue_id': str},
    usecols=['dataset'] + PRED_KEYS + [
        'actual', 'predicted'
    ]
)

assert len(aligned_recent) == 203640

assert not aligned_recent.duplicated(
    ['dataset'] + PRED_KEYS
).any()

# Unique LO and mixed evaluation conditions.

EVAL_CONDITIONS = sorted(set(
    (model, n, regime)
    for model, regime, n in CONDITIONS
) | set(
    (model, n, 'LO')
    for model in MODELS
    for n in HISTORY
))

E = len(EVAL_CONDITIONS)

evaluation_index = {
    condition: i
    for i, condition in enumerate(EVAL_CONDITIONS)
}

lo_idx = np.array([
    evaluation_index[(model, n, 'LO')]
    for model, regime, n in CONDITIONS
])

mix_idx = np.array([
    evaluation_index[(model, n, regime)]
    for model, regime, n in CONDITIONS
])

METRICS = [
    'first_gain',
    'recent_gain',
    'paired_change',
    'recent_absolute_gain'
]

def recency_effects(first_mae, recent_mae):

    f_lo = first_mae[..., lo_idx]
    f_mix = first_mae[..., mix_idx]

    r_lo = recent_mae[..., lo_idx]
    r_mix = recent_mae[..., mix_idx]

    f_abs = f_lo - f_mix
    r_abs = r_lo - r_mix

    f_rel = np.divide(
        100 * f_abs, f_lo,
        out=np.full_like(f_abs, np.nan),
        where=f_lo > 0
    )

    r_rel = np.divide(
        100 * r_abs, r_lo,
        out=np.full_like(r_abs, np.nan),
        where=r_lo > 0
    )

    return np.stack([
        f_rel,
        r_rel,
        r_rel - f_rel,
        r_abs
    ], axis=-1)


# ==========================================
# 3. RECENT-HISTORY REVALIDATION
# ==========================================

recent_summaries = []
recent_project_records = []

for dataset, prefix, expected in [
    ('TAWOS', '', 152400),
    ('NEO', 'neo_', 51240)
]:

    print("\nRECENT HISTORY:", dataset)

    frames = [
        select_recent_conditions(
            read_predictions(
                RESULTS / f'{prefix}main_predictions.csv'
            )
        ),
        read_predictions(
            RESULTS /
            f'{prefix}recent_history_predictions.csv'
        ),
        select_recent_conditions(
            read_predictions(
                MAIN /
                f'{prefix}candidate_main_predictions.csv'
            )
        ),
        aligned_recent.loc[
            aligned_recent['dataset'].eq(dataset)
        ].drop(columns='dataset').copy()
    ]

    names = [
        'original_first',
        'original_recent',
        'aligned_first',
        'aligned_recent'
    ]

    assert all(len(f) == expected for f in frames)

    paired = None

    for name, frame in zip(names, frames):

        current = frame[PRED_KEYS + [
            'actual', 'predicted'
        ]].copy()

        current[name] = np.abs(
            current['actual'] - current['predicted']
        )

        current = current.drop(columns='predicted')

        if paired is None:

            paired = current

        else:

            current = current.rename(
                columns={'actual': 'current_actual'}
            )

            paired = paired.merge(
                current,
                on=PRED_KEYS,
                validate='one_to_one'
            )

            assert len(paired) == expected

            assert np.allclose(
                paired['actual'],
                paired['current_actual']
            )

            paired = paired.drop(
                columns='current_actual'
            )

    projects = sorted(
        paired['project_id'].unique()
    )

    P = len(projects)

    assert P == (12 if dataset == 'TAWOS' else 6)

    rng = np.random.default_rng(SEED)

    project_draws = rng.integers(
        0, P, size=(B, P)
    )

    draws = np.full(
        (B, P, 2, C, 4), np.nan
    )

    observed = np.full(
        (P, 2, C, 4), np.nan
    )

    columns = pd.MultiIndex.from_tuples(
        EVAL_CONDITIONS,
        names=['model', 'history_size', 'regime']
    )

    for p_index, pid in enumerate(projects):

        block = paired.loc[
            paired['project_id'].eq(pid)
        ]

        matrices = []

        for name in names:

            matrix = block.pivot(
                index='issue_id',
                columns=[
                    'model', 'history_size', 'regime'
                ],
                values=name
            ).reindex(columns=columns)

            matrix = matrix.loc[sorted(
                matrix.index,
                key=int
            )]

            matrices.append(matrix.to_numpy(float))

        assert all(
            np.isfinite(m).all()
            for m in matrices
        )

        N = len(matrices[0])

        for v in range(2):

            observed[p_index, v] = recency_effects(
                matrices[v * 2].mean(axis=0),
                matrices[v * 2 + 1].mean(axis=0)
            )

        combined = np.concatenate(
            matrices, axis=1
        )

        rows, slots = np.where(
            project_draws == p_index
        )

        with threadpool_limits(limits=1):

            for start in range(0, len(rows), 500):

                end = min(start + 500, len(rows))

                counts = rng.multinomial(
                    N,
                    np.full(N, 1.0 / N),
                    size=end - start
                )

                means = counts @ combined / N

                for v in range(2):

                    offset = v * 2 * E

                    effects = recency_effects(
                        means[:, offset:offset + E],
                        means[:, offset + E:offset + 2 * E]
                    )

                    draws[
                        rows[start:end],
                        slots[start:end],
                        v
                    ] = effects

        print(
            f"Project {pid}: BOOTSTRAP COMPLETED",
            flush=True
        )

    point = np.median(observed, axis=0)

    boot = np.empty((B, 2, C, 4))

    for start in range(0, B, 500):

        end = min(start + 500, B)

        boot[start:end] = np.median(
            draws[start:end], axis=1
        )

    del draws
    gc.collect()

    summary = pd.DataFrame(
        CONDITIONS,
        columns=['model', 'regime', 'history_size']
    )

    summary.insert(0, 'dataset', dataset)
    summary['source_budget'] = 'fixed'

    for v, version in enumerate([
        'original', 'aligned'
    ]):

        for j, (metric, margin) in enumerate(zip(
            METRICS, [5.0, 5.0, None, 0.10]
        )):

            stats = intervals(
                boot[:, v, :, j],
                point[v, :, j],
                margin
            )

            for field in stats.columns:

                summary[
                    f'{version}_{metric}_{field}'
                ] = stats[field]

    for metric in METRICS:

        summary[f'{metric}_class_changed'] = (
            summary[f'original_{metric}_class']
            != summary[f'aligned_{metric}_class']
        )

    recent_summaries.append(summary)

    # Save updated project-level comparisons.

    for p_index, pid in enumerate(projects):

        for i, (model, regime, n) in enumerate(CONDITIONS):

            record = {
                'dataset': dataset,
                'project_id': pid,
                'model': model,
                'regime': regime,
                'history_size': n,
                'source_budget': 'fixed'
            }

            for v, version in enumerate([
                'original', 'aligned'
            ]):

                for j, metric in enumerate(METRICS):

                    record[f'{version}_{metric}'] = (
                        observed[p_index, v, i, j]
                    )

            recent_project_records.append(record)

    np.savez_compressed(
        ALIGN / f'{prefix}recent_revalidation_samples.npz',
        samples=boot,
        project_draws=project_draws,
        project_ids=np.asarray(projects),
        conditions=np.asarray(CONDITIONS, dtype=str),
        metrics=np.asarray(METRICS),
        versions=np.asarray(['original', 'aligned'])
    )

    del paired, frames, boot
    gc.collect()

recent_summary = pd.concat(
    recent_summaries, ignore_index=True
)

assert len(recent_summary) == 80

recent_projects = pd.DataFrame(
    recent_project_records
)

assert len(recent_projects) == 720

atomic_save(
    recent_summary,
    ALIGN / 'recent_revalidation_summary.csv'
)

atomic_save(
    recent_projects,
    ALIGN / 'recent_revalidation_project_comparisons.csv'
)

# ==========================================
# 4. ROLLING-ORIGIN REVALIDATION
# ==========================================

print("\n=== ROLLING-ORIGIN REVALIDATION ===")

old = pd.read_csv(
    RESULTS / 'rolling_origin_transfer_gains.csv'
)

new = pd.read_csv(
    ALIGN / 'rolling_transfer_gains.csv'
)

ROLL_KEYS = ['dataset'] + KEYS

rolling_pair = old[
    ROLL_KEYS + ['gain_pct', 'absolute_gain']
].merge(
    new[ROLL_KEYS + ['gain_pct', 'absolute_gain']],
    on=ROLL_KEYS,
    suffixes=('_original', '_aligned'),
    validate='one_to_one'
)

assert len(rolling_pair) == 1056

audit = pd.read_csv(
    AUDITS / 'rolling_origin_feasibility.csv'
)

coverage = audit.groupby(
    ['dataset', 'project_id'],
    as_index=False
).agg(
    all=('eligible_all', 'all'),
    fixed=('eligible_fixed', 'all')
)

rolling_summaries = []
rolling_boundaries = []
rolling_samples = {}

for dataset in ['TAWOS', 'NEO']:

    for budget in ['all', 'fixed']:

        projects = sorted(
            coverage.loc[
                coverage['dataset'].eq(dataset) &
                coverage[budget],
                'project_id'
            ].tolist()
        )

        P = len(projects)

        cohort = rolling_pair.loc[
            rolling_pair['dataset'].eq(dataset) &
            rolling_pair['source_budget'].eq(budget) &
            rolling_pair['project_id'].isin(projects)
        ]

        assert len(cohort) == P * C

        rng = np.random.default_rng(SEED)

        draws = rng.integers(
            0, P, size=(B, P)
        ) if P > 1 else None

        summary = pd.DataFrame(
            CONDITIONS,
            columns=['model', 'regime', 'history_size']
        )

        summary.insert(0, 'dataset', dataset)
        summary['source_budget'] = budget
        summary['projects'] = P

        columns = pd.MultiIndex.from_tuples(
            CONDITIONS,
            names=['model', 'regime', 'history_size']
        )

        if P > 1:

            rolling_samples[
                f'{dataset}_{budget}_project_draws'
            ] = draws

        rolling_samples[
            f'{dataset}_{budget}_project_ids'
        ] = np.asarray(projects)

        for version in ['original', 'aligned']:

            for metric, column, margin in [
                ('relative', 'gain_pct', 5.0),
                ('absolute', 'absolute_gain', 0.10)
            ]:

                values = cohort.pivot(
                    index='project_id',
                    columns=[
                        'model', 'regime', 'history_size'
                    ],
                    values=f'{column}_{version}'
                ).reindex(
                    index=projects,
                    columns=columns
                ).to_numpy(float)

                assert values.shape == (P, C)

                if metric == 'absolute':
                    assert np.isfinite(values).all()

                valid_projects = np.isfinite(
                    values
                ).sum(axis=0)

                point = np.array([
                    np.median(v[np.isfinite(v)])
                    if np.isfinite(v).any()
                    else np.nan
                    for v in values.T
                ])

                boot = np.full((B, C), np.nan)

                if P > 1:

                    for i in range(C):

                        # Preserve the previous
                        # zero-denominator policy.

                        if valid_projects[i] == P:

                            boot[:, i] = np.median(
                                values[:, i][draws],
                                axis=1
                            )

                stats = intervals(
                    boot,
                    point,
                    margin,
                    descriptive=(P == 1)
                )

                for field in stats.columns:

                    summary[
                        f'{version}_{metric}_{field}'
                    ] = stats[field]

                summary[
                    f'{version}_{metric}_valid_projects'
                ] = valid_projects

                rolling_samples[
                    f'{dataset}_{budget}_{version}_{metric}'
                ] = boot

        for metric in ['relative', 'absolute']:

            summary[f'{metric}_class_changed'] = (
                summary[f'original_{metric}_class']
                != summary[f'aligned_{metric}_class']
            )

        rolling_summaries.append(summary)

        for key, curve in summary.groupby(
            ['model', 'regime']
        ):

            curve = curve.sort_values('history_size')

            record = {
                'dataset': dataset,
                'source_budget': budget,
                'model': key[0],
                'regime': key[1],
                'projects': P
            }

            for version in ['original', 'aligned']:

                for metric in ['relative', 'absolute']:

                    record[
                        f'{version}_{metric}_boundary'
                    ] = boundary_status(
                        curve[f'{version}_{metric}_class']
                    )

            rolling_boundaries.append(record)

        print(
            f"{dataset} | {budget} | "
            f"{P} projects: COMPLETED"
        )

rolling_summary = pd.concat(
    rolling_summaries, ignore_index=True
)

boundaries = pd.DataFrame(
    rolling_boundaries
)

assert len(rolling_summary) == 160
assert len(boundaries) == 32

for metric in ['relative', 'absolute']:

    boundaries[f'{metric}_boundary_changed'] = (
        boundaries[f'original_{metric}_boundary']
        != boundaries[f'aligned_{metric}_boundary']
    )

atomic_save(
    rolling_summary,
    ALIGN / 'rolling_revalidation_summary.csv'
)

atomic_save(
    boundaries,
    ALIGN / 'rolling_revalidation_boundaries.csv'
)

np.savez_compressed(
    ALIGN / 'rolling_revalidation_samples.npz',
    conditions=np.asarray(CONDITIONS, dtype=str),
    **rolling_samples
)

# ==========================================
# 5. REFRESH SOURCE-ONLY COMPARISONS
# ==========================================

rolling_results = pd.read_csv(
    ALIGN / 'rolling_results.csv'
)

assert len(rolling_results) == 1944

pair_keys = [
    'dataset', 'project_id',
    'model', 'history_size'
]

lo = rolling_results.loc[
    rolling_results['regime'].eq('LO'),
    pair_keys + ['mae']
].rename(columns={'mae': 'lo_mae'})

source_only = rolling_results.loc[
    rolling_results['regime'].eq('SO')
].merge(
    lo,
    on=pair_keys,
    validate='many_to_one'
)

source_only['absolute_gain_vs_lo'] = (
    source_only['lo_mae'] - source_only['mae']
)

source_only['gain_pct_vs_lo'] = np.divide(
    100 * source_only['absolute_gain_vs_lo'],
    source_only['lo_mae'],
    out=np.full(len(source_only), np.nan),
    where=source_only['lo_mae'].to_numpy() > 0
)

assert len(source_only) == 528

atomic_save(
    source_only,
    ALIGN / 'rolling_source_only_comparison.csv'
)

# ==========================================
# 6. SAVE REVALIDATION PROTOCOL
# ==========================================

protocol = {
    'main_run': MAIN.name,
    'alignment_run': ALIGN.name,
    'seed': SEED,
    'bootstrap_repetitions': B,
    'relative_margin_pct': 5.0,
    'absolute_margin': 0.10,
    'recent_bootstrap':
        'paired_projects_and_test_issues',
    'rolling_bootstrap':
        'whole_project_trajectory',
    'matched_original_aligned_draws': True,
    'simultaneous_method':
        'maximum_absolute_deviation',
    'relative_missing_policy':
        'withhold_incomplete_curve_inference',
    'single_project_policy':
        'descriptive_only',
    'original_results_overwritten': False
}

(ALIGN / 'robustness_revalidation_protocol.json').write_text(
    json.dumps(protocol, indent=2)
)

# ==========================================
# 7. FINAL REPORT
# ==========================================

print("\n=== RECENT-HISTORY CLASSIFICATIONS ===")

for metric in METRICS:

    print("\nMetric:", metric)

    print(pd.crosstab(
        recent_summary['dataset'],
        recent_summary[f'aligned_{metric}_class']
    ).to_string())

    print(
        "Changed classifications:",
        recent_summary[
            f'{metric}_class_changed'
        ].sum()
    )

print("\n=== ESTABLISHED RECENT-HISTORY EFFECTS ===")

established = recent_summary.loc[
    recent_summary['aligned_recent_gain_class']
    .ne('inconclusive') |
    recent_summary['aligned_paired_change_class']
    .ne('inconclusive') |
    recent_summary['aligned_recent_absolute_gain_class']
    .ne('inconclusive')
]

if established.empty:

    print("None")

else:

    print(established[[
        'dataset', 'model', 'regime', 'history_size',
        'aligned_recent_gain_estimate',
        'aligned_recent_gain_class',
        'aligned_recent_absolute_gain_estimate',
        'aligned_recent_absolute_gain_sim_lower',
        'aligned_recent_absolute_gain_sim_upper',
        'aligned_recent_absolute_gain_class',
        'aligned_paired_change_class'
    ]].round(5).to_string(index=False))

print("\n=== ROLLING-ORIGIN CLASSIFICATIONS ===")

for metric in ['relative', 'absolute']:

    print("\nMetric:", metric)

    print(pd.crosstab(
        [
            rolling_summary['dataset'],
            rolling_summary['source_budget']
        ],
        rolling_summary[f'aligned_{metric}_class']
    ).to_string())

    print(
        "Changed classifications:",
        rolling_summary[f'{metric}_class_changed'].sum()
    )

print("\n=== ROLLING-ORIGIN BOUNDARIES ===")

for metric in ['relative', 'absolute']:

    print(pd.crosstab(
        [
            boundaries['dataset'],
            boundaries['source_budget']
        ],
        boundaries[f'aligned_{metric}_boundary']
    ).to_string())

    print(
        "Changed boundaries:",
        boundaries[f'{metric}_boundary_changed'].sum()
    )

print("\n=== FINAL VALIDATION ===")

print("Recent-history conditions:", len(recent_summary))
print("Recent project comparisons:", len(recent_projects))
print("Rolling-origin conditions:", len(rolling_summary))
print("Rolling-origin curves:", len(boundaries))
print("Source-only comparisons:", len(source_only))

print(
    "Established relative crossovers:",
    boundaries['aligned_relative_boundary']
    .eq('crossover').sum()
)

print(
    "Established absolute crossovers:",
    boundaries['aligned_absolute_boundary']
    .eq('crossover').sum()
)

print("Bootstrap repetitions:", B)
print("Original results overwritten: NO")
print("Output directory:", ALIGN)

print("\nFINAL ROBUSTNESS REVALIDATION: COMPLETED")