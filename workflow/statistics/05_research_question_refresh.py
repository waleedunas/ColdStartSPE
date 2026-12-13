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
import warnings

from pathlib import Path
from scipy.stats import wasserstein_distance, spearmanr

from threadpoolctl import threadpool_limits



ROOT = Path(str(_REPLICATION_ROOT))
RESULTS = ROOT / 'results'
PROCESSED = ROOT / 'data/processed'
CONFIGS = ROOT / 'configs'

MAIN = (
    RESULTS / 'controlled_regeneration'
    / 'caf0ffcdc4cf72d8'
)

FINAL = MAIN / 'final_analyses'
FINAL.mkdir(parents=True, exist_ok=True)

SEED = 42
B = 10000
HISTORY = [10, 25, 50, 100, 200]

MODELS = sorted([
    'Median',
    'TFIDF_Ridge',
    'TFIDF_SVR',
    'Embedding_Ridge',
    'SPERT_Stage1',
    'SPERT_PPO'
])

KEYS = [
    'project_id', 'model', 'history_size',
    'regime', 'source_budget'
]

DATASETS = {
    'TAWOS': {
        'prefix': '',
        'data': 'tawos_primary_candidate.csv',
        'manifest': 'split_manifest.csv',
        'projects': 12,
        'evaluations': 1944,
        'predictions': 411480
    },
    'NEO': {
        'prefix': 'neo_',
        'data': 'neo_final_dataset.csv',
        'manifest': 'neo_split_manifest.csv',
        'projects': 6,
        'evaluations': 972,
        'predictions': 138348
    }
}

def save(frame, filename):
    path = FINAL / filename
    tmp = path.with_suffix('.tmp')
    frame.to_csv(tmp, index=False)
    tmp.replace(path)

def direction(values):
    return np.where(
        values > 1e-10, 'positive',
        np.where(values < -1e-10, 'negative', 'zero')
    )

learning_records = []
secondary_parts = []
transfer_parts = []
heterogeneity_parts = []
model_heterogeneity_parts = []
compatibility_records = []
reference_records = []
influence_records = []
correlation_records = []

print("=== FINAL RESEARCH QUESTION REFRESH ===")
print("Canonical main run:", MAIN.name)

for dataset, cfg in DATASETS.items():

    print("\n" + "=" * 65)
    print("DATASET:", dataset)
    print("=" * 65)

    prefix = cfg['prefix']

    pred = pd.read_csv(
        MAIN / f'{prefix}candidate_main_predictions.csv',
        dtype={'issue_id': str},
        usecols=KEYS + ['issue_id', 'actual', 'predicted']
    )

    data = pd.read_csv(
        PROCESSED / cfg['data'],
        dtype={'issue_id': str},
        low_memory=False
    )

    manifest = pd.read_csv(
        CONFIGS / cfg['manifest'],
        dtype={'issue_id': str}
    )

    data['effective_estimation_date'] = pd.to_datetime(
        data['effective_estimation_date'],
        format='mixed',
        utc=True
    )

    assert data['issue_id'].is_unique
    data = data.set_index('issue_id', drop=False)

    projects = sorted(manifest['target_project'].unique())

    P = len(projects)
    M = len(MODELS)

    assert P == cfg['projects']
    assert len(pred) == cfg['predictions']
    assert not pred.duplicated(KEYS + ['issue_id']).any()
    assert np.isfinite(pred[['actual', 'predicted']]).all().all()
    assert pred['predicted'].ge(0).all()

    pred['absolute_error'] = np.abs(
        pred['actual'] - pred['predicted']
    )

    def get_split(pid, role):

        ids = manifest.loc[
            manifest['target_project'].eq(pid) &
            manifest['role'].eq(role)
        ].sort_values('order')['issue_id']

        return data.loc[ids].copy()

    # ======================================
    # 1. SECONDARY EVALUATION METRICS
    # ======================================

    metrics = pred.groupby(
        KEYS, as_index=False
    ).agg(
        mae=('absolute_error', 'mean'),
        mdae=('absolute_error', 'median'),
        test_size=('issue_id', 'size')
    )

    assert len(metrics) == cfg['evaluations']

    random_references = {}

    for pid in projects:

        local = get_split(pid, 'local')
        test = get_split(pid, 'test')
        reference = local.head(200)

        assert len(reference) == 200

        assert reference['effective_estimation_date'].lt(
            test['effective_estimation_date'].min()
        ).all()

        test_y = test['storypoint'].to_numpy(float)
        reference_y = reference['storypoint'].to_numpy(float)

        random_mae = np.abs(
            test_y[:, None] - reference_y[None, :]
        ).mean()

        assert random_mae > 0

        random_references[pid] = random_mae

        reference_records.append({
            'dataset': dataset,
            'project_id': pid,
            'reference_size': len(reference),
            'test_size': len(test),
            'random_guessing_mae': random_mae
        })

    metrics['random_guessing_mae'] = (
        metrics['project_id'].map(random_references)
    )

    metrics['sa'] = 100 * (
        1 - metrics['mae'] / metrics['random_guessing_mae']
    )

    assert np.isfinite(metrics['sa']).all()

    pair_keys = ['project_id', 'model', 'history_size']

    local_metrics = metrics.loc[
        metrics['regime'].eq('LO'),
        pair_keys + ['mae', 'mdae', 'sa']
    ].rename(columns={
        'mae': 'lo_mae',
        'mdae': 'lo_mdae',
        'sa': 'lo_sa'
    })

    gains = metrics.loc[
        metrics['regime'].isin(['MIX', 'MIX-BAL'])
    ].merge(
        local_metrics,
        on=pair_keys,
        validate='many_to_one'
    )

    gains['absolute_gain'] = (
        gains['lo_mae'] - gains['mae']
    )

    gains['mdae_absolute_gain'] = (
        gains['lo_mdae'] - gains['mdae']
    )

    gains['gain_pct'] = np.divide(
        100 * gains['absolute_gain'],
        gains['lo_mae'],
        out=np.full(len(gains), np.nan),
        where=gains['lo_mae'].to_numpy() > 0
    )

    gains['mdae_gain_pct'] = np.divide(
        100 * gains['mdae_absolute_gain'],
        gains['lo_mdae'],
        out=np.full(len(gains), np.nan),
        where=gains['lo_mdae'].to_numpy() > 0
    )

    gains['sa_gain_pp'] = gains['sa'] - gains['lo_sa']

    assert np.allclose(
        gains['sa_gain_pp'],
        100 * gains['absolute_gain'] /
        gains['random_guessing_mae']
    )

    assert len(gains) == P * 120

    gains['mae_direction'] = direction(
        gains['absolute_gain']
    )

    gains['mdae_direction'] = direction(
        gains['mdae_absolute_gain']
    )

    gains['metric_agreement'] = (
        gains['mae_direction'] == gains['mdae_direction']
    )

    metrics.insert(0, 'dataset', dataset)
    gains.insert(0, 'dataset', dataset)

    secondary_parts.append(metrics)
    transfer_parts.append(gains)

    print("Secondary metrics: COMPLETED")
    print("Evaluations:", len(metrics))
    print("Transfer comparisons:", len(gains))

    # ======================================
    # 2. RQ1: LOCAL LEARNING BOOTSTRAP
    # ======================================

    columns = pd.MultiIndex.from_product(
        [MODELS, HISTORY],
        names=['model', 'history_size']
    )

    rng = np.random.default_rng(SEED)

    project_draws = rng.integers(
        0, P, size=(B, P)
    )

    draws = np.full(
        (B, P, M, 5), np.nan
    )

    observed = np.full(
        (P, M, 5), np.nan
    )

    lo_pred = pred.loc[pred['regime'].eq('LO')]

    for p_index, pid in enumerate(projects):

        block = lo_pred.loc[
            lo_pred['project_id'].eq(pid)
        ]

        test = get_split(pid, 'test')

        errors = block.pivot(
            index='issue_id',
            columns=['model', 'history_size'],
            values='absolute_error'
        ).reindex(columns=columns)

        assert set(errors.index) == set(test['issue_id'])

        errors = errors.loc[sorted(errors.index, key=int)]

        matrix = errors.to_numpy(float)

        assert np.isfinite(matrix).all()

        N = len(matrix)

        observed[p_index] = matrix.mean(
            axis=0
        ).reshape(M, 5)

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

                boot_mae = (
                    counts @ matrix / N
                ).reshape(-1, M, 5)

                draws[
                    rows[start:end],
                    slots[start:end]
                ] = boot_mae

        print(f"RQ1 project {pid}: COMPLETED", flush=True)

    mae_point = np.median(observed, axis=0)
    mae_boot = np.median(draws, axis=1)

    improvement_point = np.median(
        observed[..., :1] - observed,
        axis=0
    )

    improvement_boot = np.median(
        draws[..., :1] - draws,
        axis=1
    )

    del draws

    assert np.isfinite(mae_boot).all()
    assert np.isfinite(improvement_boot).all()

    for i, model in enumerate(MODELS):

        radius = np.percentile(
            np.max(
                np.abs(
                    improvement_boot[:, i, 1:] -
                    improvement_point[i, 1:]
                ),
                axis=1
            ),
            95
        )

        for j, n in enumerate(HISTORY):

            mae_l, mae_u = np.percentile(
                mae_boot[:, i, j],
                [2.5, 97.5]
            )

            imp_l, imp_u = np.percentile(
                improvement_boot[:, i, j],
                [2.5, 97.5]
            )

            imp = improvement_point[i, j]

            sim_l = imp - radius if j else np.nan
            sim_u = imp + radius if j else np.nan

            classification = (
                'reference' if j == 0
                else 'improved' if sim_l > 0
                else 'worsened' if sim_u < 0
                else 'inconclusive'
            )

            learning_records.append({
                'dataset': dataset,
                'model': model,
                'history_size': n,
                'median_project_mae': mae_point[i, j],
                'mae_ci_lower': mae_l,
                'mae_ci_upper': mae_u,
                'median_paired_improvement': imp,
                'improvement_ci_lower': imp_l,
                'improvement_ci_upper': imp_u,
                'sim_improvement_lower': sim_l,
                'sim_improvement_upper': sim_u,
                'learning_class': classification
            })

    np.savez_compressed(
        FINAL / f'{prefix}local_learning_bootstrap.npz',
        mae=mae_boot,
        improvement=improvement_boot,
        project_draws=project_draws,
        project_ids=np.asarray(projects),
        models=np.asarray(MODELS),
        history_sizes=np.asarray(HISTORY)
    )

    # ======================================
    # 3. RQ3: PROJECT HETEROGENEITY
    # ======================================

    gains['positive_descriptive'] = gains['gain_pct'].gt(5)
    gains['negative_descriptive'] = gains['gain_pct'].lt(-5)

    gains['within_margin_descriptive'] = (
        gains['gain_pct'].abs().le(5)
    )

    gains['undefined_relative'] = gains['gain_pct'].isna()

    aggregations = {
        'comparisons': ('gain_pct', 'size'),
        'median_gain_pct': ('gain_pct', 'median'),
        'median_absolute_gain': ('absolute_gain', 'median'),
        'minimum_gain_pct': ('gain_pct', 'min'),
        'maximum_gain_pct': ('gain_pct', 'max'),
        'positive_conditions': ('positive_descriptive', 'sum'),
        'negative_conditions': ('negative_descriptive', 'sum'),
        'within_margin_conditions': (
            'within_margin_descriptive', 'sum'
        ),
        'undefined_conditions': ('undefined_relative', 'sum')
    }

    heterogeneity_parts.append(
        gains.groupby(
            ['dataset', 'project_id'],
            as_index=False
        ).agg(**aggregations)
    )

    model_heterogeneity_parts.append(
        gains.groupby(
            ['dataset', 'project_id', 'model'],
            as_index=False
        ).agg(**aggregations)
    )

    # Leave-one-project-out influence.
    # Record each omission without interpreting
    # identical median changes as equal influence.

    condition_keys = [
        'model', 'source_budget',
        'regime', 'history_size'
    ]

    for condition, group in gains.groupby(condition_keys):

        full_relative = group['gain_pct'].median()
        full_absolute = group['absolute_gain'].median()

        for pid in projects:

            subset = group.loc[
                group['project_id'].ne(pid)
            ]

            influence_records.append({
                'dataset': dataset,
                **dict(zip(condition_keys, condition)),
                'omitted_project': pid,
                'full_median_gain_pct': full_relative,
                'loo_median_gain_pct': subset['gain_pct'].median(),
                'relative_change_pp': (
                    subset['gain_pct'].median() - full_relative
                ),
                'absolute_change': (
                    subset['absolute_gain'].median() - full_absolute
                )
            })

    print("RQ3 heterogeneity: COMPLETED")

    # ======================================
    # 4. RQ4: TRAINING-ONLY COMPATIBILITY
    # ======================================

    compatibility = []

    for pid in projects:

        local = get_split(pid, 'local')
        source = get_split(pid, 'source_fixed')
        test = get_split(pid, 'test')

        cutoff = test['effective_estimation_date'].min()

        assert source['effective_estimation_date'].lt(cutoff).all()

        counts = source['project_id'].value_counts()

        weights = source['project_id'].map(
            1.0 / (len(counts) * counts)
        ).to_numpy(float)

        assert np.isclose(weights.sum(), 1)

        for n in HISTORY:

            history = local.head(n)

            assert history['effective_estimation_date'].lt(
                cutoff
            ).all()

            y_local = history['storypoint'].to_numpy(float)
            y_source = source['storypoint'].to_numpy(float)

            distance = wasserstein_distance(
                y_local,
                y_source,
                v_weights=weights
            )

            compatibility.append({
                'dataset': dataset,
                'project_id': pid,
                'history_size': n,
                'wasserstein_distance': distance,
                'normalized_distance': (
                    distance / max(y_local.mean(), 1.0)
                ),
                'source_projects': len(counts)
            })

    compatibility = pd.DataFrame(compatibility)

    selected = gains.loc[
        gains['regime'].eq('MIX-BAL') &
        gains['source_budget'].eq('fixed')
    ]

    linked = selected.merge(
        compatibility,
        on=['dataset', 'project_id', 'history_size'],
        validate='many_to_one'
    )

    assert len(linked) == P * 30

    compatibility_records.append(linked)

    project_compatibility = linked.groupby(
        ['dataset', 'project_id'],
        as_index=False
    ).agg(
        normalized_distance=('normalized_distance', 'median'),
        median_gain_pct=('gain_pct', 'median'),
        median_absolute_gain=('absolute_gain', 'median')
    )

    save(
        project_compatibility,
        f'{prefix}project_compatibility_summary.csv'
    )

    for metric in ['median_gain_pct', 'median_absolute_gain']:

        rho = spearmanr(
            project_compatibility['normalized_distance'],
            project_compatibility[metric]
        ).statistic

        loo_rhos = []

        for pid in projects:

            subset = project_compatibility.loc[
                project_compatibility['project_id'].ne(pid)
            ]

            with warnings.catch_warnings():

                warnings.simplefilter('ignore')

                loo_rhos.append(spearmanr(
                    subset['normalized_distance'],
                    subset[metric]
                ).statistic)

        finite = np.asarray(loo_rhos)
        finite = finite[np.isfinite(finite)]

        correlation_records.append({
            'dataset': dataset,
            'projects': P,
            'transfer_metric': metric,
            'spearman_rho': rho,
            'loo_minimum_rho': finite.min() if len(finite) else np.nan,
            'loo_maximum_rho': finite.max() if len(finite) else np.nan
        })

    print("RQ4 compatibility: COMPLETED")

# ==========================================
# 5. CONSOLIDATE FINAL ANALYSES
# ==========================================

learning = pd.DataFrame(learning_records)
secondary = pd.concat(secondary_parts, ignore_index=True)
transfer = pd.concat(transfer_parts, ignore_index=True)

heterogeneity = pd.concat(
    heterogeneity_parts, ignore_index=True
)

model_heterogeneity = pd.concat(
    model_heterogeneity_parts, ignore_index=True
)

compatibility = pd.concat(
    compatibility_records, ignore_index=True
)

correlations = pd.DataFrame(correlation_records)
influence = pd.DataFrame(influence_records)
references = pd.DataFrame(reference_records)

assert len(learning) == 60
assert len(secondary) == 2916
assert len(transfer) == 2160
assert len(heterogeneity) == 18
assert len(model_heterogeneity) == 108
assert len(compatibility) == 540
assert len(correlations) == 4
assert len(influence) == 2160
assert len(references) == 18

metric_agreement = transfer.groupby(
    ['dataset', 'model'],
    as_index=False
).agg(
    comparisons=('metric_agreement', 'size'),
    agreement_pct=('metric_agreement', 'mean'),
    median_mae_gain=('absolute_gain', 'median'),
    median_mdae_gain=('mdae_absolute_gain', 'median'),
    median_sa_gain_pp=('sa_gain_pp', 'median')
)

metric_agreement['agreement_pct'] *= 100

condition_summary = transfer.groupby(
    [
        'dataset', 'model', 'source_budget',
        'regime', 'history_size'
    ],
    as_index=False
).agg(
    median_relative_gain=('gain_pct', 'median'),
    median_mae_gain=('absolute_gain', 'median'),
    median_mdae_gain=('mdae_absolute_gain', 'median'),
    median_sa_gain_pp=('sa_gain_pp', 'median')
)

condition_summary['metric_agreement'] = (
    direction(condition_summary['median_mae_gain']) ==
    direction(condition_summary['median_mdae_gain'])
)

assert len(condition_summary) == 240

denominator_audit = transfer[[
    'dataset', 'project_id', 'model',
    'history_size', 'regime', 'source_budget',
    'lo_mae', 'mae', 'gain_pct', 'absolute_gain',
    'lo_mdae', 'mdae', 'mdae_gain_pct',
    'mdae_absolute_gain'
]].copy()

# ==========================================
# 6. SAVE CANONICAL RESULTS
# ==========================================

outputs = {
    'final_local_learning_curves.csv': learning,
    'final_secondary_metrics.csv': secondary,
    'final_secondary_transfer_gains.csv': transfer,
    'final_metric_model_agreement.csv': metric_agreement,
    'final_metric_condition_summary.csv': condition_summary,
    'final_project_heterogeneity.csv': heterogeneity,
    'final_project_model_heterogeneity.csv': model_heterogeneity,
    'final_project_influence.csv': influence,
    'final_gain_denominator_audit.csv': denominator_audit,
    'final_compatibility_transfer_analysis.csv': compatibility,
    'final_compatibility_correlations.csv': correlations,
    'final_sa_reference_audit.csv': references
}

for filename, frame in outputs.items():
    save(frame, filename)

(FINAL / 'analysis_protocol.json').write_text(
    json.dumps({
        'canonical_main_run': MAIN.name,
        'bootstrap_seed': SEED,
        'bootstrap_repetitions': B,
        'history_grid': HISTORY,
        'local_learning_reference': 10,
        'relative_transfer_margin_pct': 5,
        'absolute_transfer_margin': 0.10,
        'sa_reference': 'first_200_local_history',
        'compatibility_measure':
            'project_balanced_normalized_wasserstein',
        'compatibility_regime': 'MIX-BAL',
        'compatibility_budget': 'fixed',
        'original_results_overwritten': False
    }, indent=2)
)

# ==========================================
# 7. FINAL REPORT
# ==========================================

print("\n=== RQ1: LOCAL LEARNING CLASSIFICATIONS ===\n")

print(pd.crosstab(
    learning['dataset'],
    learning['learning_class']
).to_string())

print("\n=== RQ1: LEARNING AT N=200 ===\n")

print(learning.loc[
    learning['history_size'].eq(200)
].round(5).to_string(index=False))

print("\n=== RQ3: PROJECT HETEROGENEITY ===\n")

print(
    heterogeneity.sort_values(
        ['dataset', 'median_gain_pct']
    ).round(4).to_string(index=False)
)

print("\n=== SECONDARY METRIC AGREEMENT ===\n")

print(metric_agreement.round(4).to_string(index=False))

print("\nProject-level agreement (%)")

print(
    (100 * transfer.groupby('dataset')['metric_agreement'].mean())
    .round(4).to_string()
)

print("\nCondition-level agreement (%)")

print(
    (100 * condition_summary.groupby('dataset')['metric_agreement'].mean())
    .round(4).to_string()
)

print("\n=== RQ4: COMPATIBILITY CORRELATIONS ===\n")

print(correlations.round(5).to_string(index=False))

print("\n=== FINAL VALIDATION ===\n")

print("Local learning summaries:", len(learning))
print("Secondary metric evaluations:", len(secondary))
print("Transfer comparisons:", len(transfer))
print("Transfer condition summaries:", len(condition_summary))
print("Project heterogeneity summaries:", len(heterogeneity))
print("Project-model summaries:", len(model_heterogeneity))
print("Leave-one-project-out calculations:", len(influence))
print("Compatibility comparisons:", len(compatibility))
print("Undefined SA values:", secondary['sa'].isna().sum())
print("Undefined relative MdAE gains:",
      transfer['mdae_gain_pct'].isna().sum())

print("New models trained: 0")
print("Original results overwritten: NO")
print("Output directory:", FINAL)

print("\nFINAL RESEARCH QUESTION REFRESH: COMPLETED")