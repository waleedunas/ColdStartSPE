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

RUN_ID = 'd972ea3873dd5c2a'

OUTPUT = (
    RESULTS / 'controlled_regeneration' / RUN_ID
)

SEED = 42
B = 10000
REL_MARGIN = 5.0
ABS_MARGIN = 0.10

HISTORY = [10, 25, 50, 100, 200]

BASELINES = [
    'Median',
    'TFIDF_Ridge',
    'TFIDF_SVR',
    'Embedding_Ridge'
]

MODELS = sorted(BASELINES + [
    'SPERT_Stage1',
    'SPERT_PPO'
])

KEYS = [
    'project_id',
    'model',
    'history_size',
    'regime',
    'source_budget'
]

PRED_KEYS = KEYS + ['issue_id']

CONDITION_KEYS = [
    'model',
    'source_budget',
    'regime',
    'history_size'
]

CONDITIONS = sorted(product(
    MODELS,
    ['all', 'fixed'],
    ['MIX', 'MIX-BAL'],
    HISTORY
))

assert len(CONDITIONS) == 120

# ==========================================
# 1. LOAD REGENERATED BASELINES
# ==========================================

regenerated = pd.read_csv(
    OUTPUT / 'baseline_predictions.csv',
    dtype={'issue_id': str},
    low_memory=False
)

repeatability = pd.read_csv(
    OUTPUT / 'repeatability_audit.csv'
)

assert len(regenerated) == 366552
assert len(repeatability) == 72
assert repeatability['repeatability_pass'].all()

assert set(regenerated['model']) == set(BASELINES)

assert not regenerated.duplicated(
    ['dataset'] + PRED_KEYS
).any()

print("=== STATISTICAL CONCLUSION REVALIDATION ===\n")
print("Controlled run:", RUN_ID)
print("Repeatability checks: 72/72 PASSED")

# ==========================================
# 2. STATISTICAL UTILITIES
# ==========================================

def atomic_save(frame, path):

    temporary = path.with_suffix('.tmp')

    frame.to_csv(temporary, index=False)
    temporary.replace(path)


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


def boundary_status(states):

    states = list(states)

    if all(x == 'positive' for x in states):
        return 'always_positive'

    if all(
        x in ['negative', 'negligible']
        for x in states
    ):
        return 'never_positive'

    for i in range(1, len(states) - 1):

        if (
            states[i - 1] == 'positive'
            and all(
                x in ['negative', 'negligible']
                for x in states[i:]
            )
        ):
            return 'crossover'

    if 'inconclusive' in states:
        return 'unresolved'

    return 'nonmonotonic'


def calculate_gains(mae, lo_idx, mix_idx):

    lo = mae[..., lo_idx]
    mixed = mae[..., mix_idx]

    absolute = lo - mixed

    relative = np.divide(
        100 * absolute,
        lo,
        out=np.full_like(absolute, np.nan),
        where=lo > 0
    )

    return relative, absolute


def summarize_interval(samples, point, margin):

    C = len(point)

    result = {
        'pointwise_lower': np.full(C, np.nan),
        'pointwise_upper': np.full(C, np.nan),
        'simultaneous_lower': np.full(C, np.nan),
        'simultaneous_upper': np.full(C, np.nan),
        'valid_repetitions': np.zeros(C, dtype=int),
        'valid_curve_repetitions': np.zeros(C, dtype=int)
    }

    for i in range(C):

        valid = np.isfinite(samples[:, i])

        result['valid_repetitions'][i] = valid.sum()

        if valid.sum() == B:

            lower, upper = np.percentile(
                samples[:, i],
                [2.5, 97.5]
            )

            result['pointwise_lower'][i] = lower
            result['pointwise_upper'][i] = upper

    # Each consecutive group of five conditions
    # constitutes one complete history-size curve.

    for start in range(0, C, 5):

        idx = np.arange(start, start + 5)

        valid = np.isfinite(
            samples[:, idx]
        ).all(axis=1)

        result['valid_curve_repetitions'][idx] = (
            valid.sum()
        )

        if valid.sum() == B:

            deviation = np.max(
                np.abs(
                    samples[:, idx] - point[idx]
                ),
                axis=1
            )

            radius = np.percentile(deviation, 95)

            result['simultaneous_lower'][idx] = (
                point[idx] - radius
            )

            result['simultaneous_upper'][idx] = (
                point[idx] + radius
            )

    result['pointwise_class'] = [
        classify(l, u, margin)
        for l, u in zip(
            result['pointwise_lower'],
            result['pointwise_upper']
        )
    ]

    result['simultaneous_class'] = [
        classify(l, u, margin)
        for l, u in zip(
            result['simultaneous_lower'],
            result['simultaneous_upper']
        )
    ]

    # Conservative envelope of the two intervals.

    result['envelope_lower'] = np.minimum(
        result['pointwise_lower'],
        result['simultaneous_lower']
    )

    result['envelope_upper'] = np.maximum(
        result['pointwise_upper'],
        result['simultaneous_upper']
    )

    result['envelope_class'] = [
        classify(l, u, margin)
        for l, u in zip(
            result['envelope_lower'],
            result['envelope_upper']
        )
    ]

    return result


# ==========================================
# 3. ANALYZE BOTH DATASETS
# ==========================================

summary_parts = []
boundary_records = []
comparison_parts = []
local_records = []

DATASETS = {
    'TAWOS': {
        'prefix': '',
        'projects': 12,
        'predictions': 411480,
        'evaluations': 1944
    },
    'NEO': {
        'prefix': 'neo_',
        'projects': 6,
        'predictions': 138348,
        'evaluations': 972
    }
}

for dataset, cfg in DATASETS.items():

    print("\n" + "=" * 65)
    print("DATASET:", dataset)
    print("=" * 65)

    prefix = cfg['prefix']

    original = pd.read_csv(
        RESULTS / f'{prefix}main_predictions.csv',
        dtype={'issue_id': str},
        usecols=PRED_KEYS + ['actual', 'predicted']
    )

    replacement = regenerated.loc[
        regenerated['dataset'].eq(dataset),
        PRED_KEYS + ['actual', 'predicted']
    ].copy()

    spert = original.loc[
        ~original['model'].isin(BASELINES)
    ].copy()

    candidate = pd.concat([
        replacement,
        spert
    ], ignore_index=True)

    assert len(candidate) == cfg['predictions']
    assert len(original) == len(candidate)

    assert not candidate.duplicated(
        PRED_KEYS
    ).any()

    assert np.isfinite(
        candidate['predicted']
    ).all()

    assert candidate['predicted'].ge(0).all()

    paired = original.merge(
        candidate,
        on=PRED_KEYS,
        suffixes=('_original', '_candidate'),
        validate='one_to_one'
    )

    assert len(paired) == len(original)

    assert np.allclose(
        paired['actual_original'],
        paired['actual_candidate']
    )

    unchanged = paired.loc[
        ~paired['model'].isin(BASELINES)
    ]

    assert np.array_equal(
        unchanged['predicted_original'].to_numpy(),
        unchanged['predicted_candidate'].to_numpy()
    )

    print("SPERT predictions: IDENTICAL")

    for version in ['original', 'candidate']:

        paired[f'error_{version}'] = np.abs(
            paired[f'actual_{version}'] -
            paired[f'predicted_{version}']
        )

    candidate['absolute_error'] = np.abs(
        candidate['actual'] -
        candidate['predicted']
    )

    candidate_results = candidate.groupby(
        KEYS, as_index=False
    ).agg(
        mae=('absolute_error', 'mean'),
        mdae=('absolute_error', 'median'),
        test_size=('issue_id', 'size')
    )

    assert len(candidate_results) == cfg['evaluations']

    atomic_save(
        candidate,
        OUTPUT / f'{prefix}candidate_main_predictions.csv'
    )

    atomic_save(
        candidate_results,
        OUTPUT / f'{prefix}candidate_main_results.csv'
    )

    # Project-level transfer gains.

    local = candidate_results.loc[
        candidate_results['regime'].eq('LO'),
        ['project_id', 'model', 'history_size', 'mae']
    ].rename(columns={'mae': 'lo_mae'})

    gains = candidate_results.loc[
        candidate_results['regime'].isin(
            ['MIX', 'MIX-BAL']
        )
    ].merge(
        local,
        on=['project_id', 'model', 'history_size'],
        validate='many_to_one'
    )

    gains['absolute_gain'] = (
        gains['lo_mae'] - gains['mae']
    )

    gains['gain_pct'] = np.divide(
        100 * gains['absolute_gain'],
        gains['lo_mae'],
        out=np.full(len(gains), np.nan),
        where=gains['lo_mae'].to_numpy() > 0
    )

    atomic_save(
        gains,
        OUTPUT / f'{prefix}candidate_main_transfer_gains.csv'
    )

    projects = sorted(
        paired['project_id'].unique()
    )

    P = len(projects)
    C = len(CONDITIONS)

    assert P == cfg['projects']

    # Unique evaluation columns for each project.

    evaluation_conditions = sorted(set(
        (model, budget, regime, n)
        for model, budget, regime, n in CONDITIONS
    ) | set(
        (model, 'none', 'LO', n)
        for model in MODELS
        for n in HISTORY
    ))

    evaluation_index = {
        c: i
        for i, c in enumerate(evaluation_conditions)
    }

    E = len(evaluation_conditions)

    lo_idx = np.array([
        evaluation_index[(model, 'none', 'LO', n)]
        for model, budget, regime, n in CONDITIONS
    ])

    mix_idx = np.array([
        evaluation_index[(model, budget, regime, n)]
        for model, budget, regime, n in CONDITIONS
    ])

    # ======================================
    # 4. MATCHED HIERARCHICAL BOOTSTRAP
    # ======================================

    rng = np.random.default_rng(SEED)

    project_draws = rng.integers(
        0, P, size=(B, P)
    )

    # Axes:
    # repetitions, project occurrences,
    # original/candidate, relative/absolute,
    # transfer conditions.

    draws = np.full(
        (B, P, 2, 2, C),
        np.nan,
        dtype=np.float64
    )

    observed = np.full(
        (P, 2, 2, C),
        np.nan
    )

    ordered_columns = pd.MultiIndex.from_tuples(
        evaluation_conditions,
        names=CONDITION_KEYS
    )

    for p_index, pid in enumerate(projects):

        block = paired.loc[
            paired['project_id'].eq(pid)
        ]

        matrices = []

        for version in ['original', 'candidate']:

            matrix = block.pivot(
                index='issue_id',
                columns=CONDITION_KEYS,
                values=f'error_{version}'
            ).reindex(columns=ordered_columns)

            # Deterministic numeric ordering
            # for numeric issue identifiers.

            ordered_ids = sorted(
                matrix.index,
                key=lambda x: int(x)
            )

            matrix = matrix.loc[ordered_ids]

            matrices.append(matrix)

        assert matrices[0].index.equals(
            matrices[1].index
        )

        old_errors = matrices[0].to_numpy(float)
        new_errors = matrices[1].to_numpy(float)

        assert np.isfinite(old_errors).all()
        assert np.isfinite(new_errors).all()

        N = len(old_errors)

        for v, errors in enumerate([
            old_errors, new_errors
        ]):

            relative, absolute = calculate_gains(
                errors.mean(axis=0),
                lo_idx,
                mix_idx
            )

            observed[p_index, v, 0] = relative
            observed[p_index, v, 1] = absolute

        combined = np.concatenate([
            old_errors,
            new_errors
        ], axis=1)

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

                boot_mae = counts @ combined / N

                for v in range(2):

                    current = boot_mae[
                        :, v * E:(v + 1) * E
                    ]

                    relative, absolute = calculate_gains(
                        current, lo_idx, mix_idx
                    )

                    draws[
                        rows[start:end],
                        slots[start:end],
                        v, 0, :
                    ] = relative

                    draws[
                        rows[start:end],
                        slots[start:end],
                        v, 1, :
                    ] = absolute

        print(
            f"Project {pid}: BOOTSTRAP COMPLETED",
            flush=True
        )

    point = np.median(observed, axis=0)

    boot = np.empty((B, 2, 2, C))

    # Aggregate in chunks to limit memory use.

    for start in range(0, B, 500):

        end = min(start + 500, B)

        boot[start:end] = np.median(
            draws[start:end],
            axis=1
        )

    del draws
    gc.collect()

    assert np.isfinite(point).all()
    assert np.isfinite(boot[:, :, 1, :]).all()

    # Confirm unchanged neural effects are identical
    # under the same bootstrap draws.

    neural_idx = [
        i for i, c in enumerate(CONDITIONS)
        if c[0].startswith('SPERT')
    ]

    assert np.array_equal(
        boot[:, 0, :, neural_idx],
        boot[:, 1, :, neural_idx],
        equal_nan=True
    )

    # ======================================
    # 5. CONFIDENCE INTERVALS
    # ======================================

    summary = pd.DataFrame(
        CONDITIONS,
        columns=CONDITION_KEYS
    )

    summary.insert(0, 'dataset', dataset)

    for v, version in enumerate([
        'original', 'candidate'
    ]):

        for metric_index, metric, margin in [
            (0, 'relative', REL_MARGIN),
            (1, 'absolute', ABS_MARGIN)
        ]:

            estimates = point[v, metric_index]

            samples = boot[:, v, metric_index]

            intervals = summarize_interval(
                samples, estimates, margin
            )

            name = f'{version}_{metric}'

            summary[f'{name}_estimate'] = estimates

            for field, values in intervals.items():

                summary[f'{name}_{field}'] = values

    for metric in ['relative', 'absolute']:

        summary[f'{metric}_estimate_change'] = (
            summary[f'candidate_{metric}_estimate'] -
            summary[f'original_{metric}_estimate']
        )

        for method in [
            'pointwise',
            'simultaneous',
            'envelope'
        ]:

            summary[f'{metric}_{method}_changed'] = (
                summary[f'candidate_{metric}_{method}_class']
                !=
                summary[f'original_{metric}_{method}_class']
            )

    # ======================================
    # 6. COMPARE WITH HISTORICAL INFERENCE
    # ======================================

    historical = pd.read_csv(
        RESULTS /
        f'{prefix}hierarchical_bootstrap_summary.csv'
    )

    historical = historical[
        CONDITION_KEYS + [
            'median_gain_pct',
            'median_absolute_gain',
            'simultaneous_class',
            'absolute_class'
        ]
    ].rename(columns={
        'median_gain_pct': 'historical_relative_estimate',
        'median_absolute_gain': 'historical_absolute_estimate',
        'simultaneous_class': 'historical_relative_class',
        'absolute_class': 'historical_absolute_class'
    })

    for column in [
        'historical_relative_class',
        'historical_absolute_class'
    ]:

        historical[column] = (
            historical[column]
            .astype(str)
            .str.strip()
            .str.lower()
        )

    summary = summary.merge(
        historical,
        on=CONDITION_KEYS,
        validate='one_to_one'
    )

    assert len(summary) == C

    # Original point estimates must match
    # the previously saved statistical results.

    assert np.allclose(
        summary['historical_relative_estimate'],
        summary['original_relative_estimate'],
        atol=1e-6,
        rtol=1e-6
    )

    assert np.allclose(
        summary['historical_absolute_estimate'],
        summary['original_absolute_estimate'],
        atol=1e-6,
        rtol=1e-6
    )

    for metric in ['relative', 'absolute']:

        summary[f'{metric}_historical_reanalysis_changed'] = (
            summary[f'historical_{metric}_class'] !=
            summary[f'original_{metric}_simultaneous_class']
        )

    # ======================================
    # 7. TRANSFER BOUNDARY REVALIDATION
    # ======================================

    for key, curve in summary.groupby([
        'model', 'source_budget', 'regime'
    ]):

        curve = curve.sort_values('history_size')

        assert len(curve) == 5

        record = {
            'dataset': dataset,
            'model': key[0],
            'source_budget': key[1],
            'regime': key[2]
        }

        for version in ['original', 'candidate']:

            for metric in ['relative', 'absolute']:

                for method in [
                    'simultaneous', 'envelope'
                ]:

                    column = (
                        f'{version}_{metric}_{method}_class'
                    )

                    record[
                        f'{version}_{metric}_{method}_boundary'
                    ] = boundary_status(curve[column])

        boundary_records.append(record)

    # ======================================
    # 8. LOCAL LEARNING DESCRIPTIVE CHECK
    # ======================================

    local_errors = paired.loc[
        paired['regime'].eq('LO')
    ].groupby(
        ['project_id', 'model', 'history_size'],
        as_index=False
    ).agg(
        original_mae=('error_original', 'mean'),
        candidate_mae=('error_candidate', 'mean')
    )

    local_summary = local_errors.groupby(
        ['model', 'history_size'],
        as_index=False
    ).agg(
        original_median_mae=('original_mae', 'median'),
        candidate_median_mae=('candidate_mae', 'median')
    )

    local_summary.insert(0, 'dataset', dataset)

    local_summary['difference'] = (
        local_summary['candidate_median_mae'] -
        local_summary['original_median_mae']
    )

    local_records.append(local_summary)

    summary_parts.append(summary)

    np.savez_compressed(
        OUTPUT / f'{prefix}revalidation_bootstrap_samples.npz',
        samples=boot,
        project_draws=project_draws,
        project_ids=np.asarray(projects),
        conditions=np.asarray(CONDITIONS, dtype=str),
        versions=np.asarray(['original', 'candidate']),
        metrics=np.asarray(['relative', 'absolute'])
    )

    print("\nCandidate relative simultaneous classes:")

    print(
        summary[
            'candidate_relative_simultaneous_class'
        ].value_counts().to_string()
    )

    print("\nCandidate absolute simultaneous classes:")

    print(
        summary[
            'candidate_absolute_simultaneous_class'
        ].value_counts().to_string()
    )

    del boot, paired, original, candidate
    gc.collect()

# ==========================================
# 9. CONSOLIDATE BOTH DATASETS
# ==========================================

final_summary = pd.concat(
    summary_parts,
    ignore_index=True
)

boundaries = pd.DataFrame(boundary_records)

local_comparison = pd.concat(
    local_records,
    ignore_index=True
)

assert len(final_summary) == 240
assert len(boundaries) == 48
assert len(local_comparison) == 60

for metric in ['relative', 'absolute']:

    for method in ['simultaneous', 'envelope']:

        boundaries[
            f'{metric}_{method}_boundary_changed'
        ] = (
            boundaries[f'original_{metric}_{method}_boundary']
            !=
            boundaries[f'candidate_{metric}_{method}_boundary']
        )

atomic_save(
    final_summary,
    OUTPUT / 'statistical_revalidation_summary.csv'
)

atomic_save(
    boundaries,
    OUTPUT / 'statistical_revalidation_boundaries.csv'
)

atomic_save(
    local_comparison,
    OUTPUT / 'local_learning_revalidation.csv'
)

with open(
    OUTPUT / 'statistical_revalidation_protocol.json',
    'w'
) as f:

    json.dump({
        'run_id': RUN_ID,
        'bootstrap_seed': SEED,
        'bootstrap_repetitions': B,
        'matched_original_candidate_draws': True,
        'aggregation': 'median_project_effect',
        'resampling': 'projects_and_test_issues',
        'issue_order': 'numeric_issue_id',
        'relative_margin': REL_MARGIN,
        'absolute_margin': ABS_MARGIN,
        'confidence_level': 0.95,
        'original_results_overwritten': False
    }, f, indent=2)

# ==========================================
# 10. FINAL REPORT
# ==========================================

print("\n=== SIMULTANEOUS CLASSIFICATION AGREEMENT ===\n")

for metric in ['relative', 'absolute']:

    print("\nMetric:", metric)

    print(pd.crosstab(
        final_summary[
            f'original_{metric}_simultaneous_class'
        ],
        final_summary[
            f'candidate_{metric}_simultaneous_class'
        ]
    ).to_string())

print("\n=== CONSERVATIVE ENVELOPE CLASSIFICATIONS ===\n")

for metric in ['relative', 'absolute']:

    print("\nMetric:", metric)

    print(pd.crosstab(
        final_summary['dataset'],
        final_summary[
            f'candidate_{metric}_envelope_class'
        ]
    ).to_string())

print("\n=== CANDIDATE TRANSFER BOUNDARIES ===\n")

for metric in ['relative', 'absolute']:

    print("\nMetric:", metric)

    print(pd.crosstab(
        boundaries['dataset'],
        boundaries[
            f'candidate_{metric}_envelope_boundary'
        ]
    ).to_string())

print("\n=== LARGEST TRANSFER EFFECT CHANGES ===\n")

effect_changes = final_summary.groupby(
    ['dataset', 'model'],
    as_index=False
).agg(
    max_relative_change_pp=(
        'relative_estimate_change',
        lambda x: x.abs().max()
    ),
    max_absolute_change=(
        'absolute_estimate_change',
        lambda x: x.abs().max()
    )
)

print(effect_changes.round(6).to_string(index=False))

print("\n=== LOCAL LEARNING AT N=200 ===\n")

print(
    local_comparison.loc[
        local_comparison['history_size'].eq(200)
    ].round(6).to_string(index=False)
)

print("\n=== FINAL VALIDATION ===\n")

print("Transfer conditions:", len(final_summary))
print("Transfer curves:", len(boundaries))

for metric in ['relative', 'absolute']:

    print(
        f"{metric} simultaneous classification changes:",
        final_summary[
            f'{metric}_simultaneous_changed'
        ].sum()
    )

    print(
        f"{metric} envelope classification changes:",
        final_summary[
            f'{metric}_envelope_changed'
        ].sum()
    )

    print(
        f"{metric} historical reanalysis differences:",
        final_summary[
            f'{metric}_historical_reanalysis_changed'
        ].sum()
    )

    print(
        f"{metric} envelope boundary changes:",
        boundaries[
            f'{metric}_envelope_boundary_changed'
        ].sum()
    )

    print(
        f"{metric} candidate crossovers:",
        boundaries[
            f'candidate_{metric}_envelope_boundary'
        ].eq('crossover').sum()
    )

print("Bootstrap repetitions:", B)
print("SPERT predictions changed: NO")
print("Original results overwritten: NO")
print("Output directory:", OUTPUT)

print("\nSTATISTICAL CONCLUSION REVALIDATION: COMPLETED")