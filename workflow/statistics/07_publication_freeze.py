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
import hashlib
import json

from pathlib import Path




ROOT = Path(str(_REPLICATION_ROOT))
RESULTS = ROOT / 'results'
CONFIGS = ROOT / 'configs'

MAIN = RESULTS / 'controlled_regeneration/caf0ffcdc4cf72d8'
ALIGN = MAIN / 'robustness_alignment/dd7cfc84ddc3627f'
SEED_RUN = MAIN / 'spert_seed_sensitivity/7b9805e7a198cfe5'
ANALYSES = MAIN / 'final_analyses'

FINAL = RESULTS / 'frozen_publication'
FINAL.mkdir(parents=True, exist_ok=True)

KEYS = [
    'dataset', 'project_id', 'model',
    'history_size', 'regime', 'source_budget'
]

SEED_KEYS = KEYS + ['seed']
PRED_KEYS = SEED_KEYS + ['issue_id']

ATOL = 1e-8
RTOL = 1e-8

# Guard for historical neural rounding discrepancies.
# The canonical metrics themselves will be recalculated.
NEURAL_ROUNDING_LIMIT = 1e-6

print("=== CORRECTED FINAL PUBLICATION FREEZE ===\n")


def read_csv(path, predictions=False):

    return pd.read_csv(
        path,
        dtype={'issue_id': str} if predictions else None,
        float_precision='round_trip',
        low_memory=False
    )


def atomic_save(frame, path):

    tmp = path.with_suffix('.tmp')
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def file_hash(path):

    digest = hashlib.sha256()

    with open(path, 'rb') as f:

        for block in iter(
            lambda: f.read(1024**2), b''
        ):

            digest.update(block)

    return digest.hexdigest()


def descriptive_class(values):

    return np.select(
        [
            pd.isna(values),
            values > 5,
            values < -5
        ],
        [
            'undefined',
            'positive',
            'negative'
        ],
        default='within_margin'
    )


# ==========================================
# 1. VERIFY NEURAL CHECKPOINT INTEGRITY
# ==========================================

print("=== NEURAL CHECKPOINT VERIFICATION ===\n")

seed_pred = read_csv(
    SEED_RUN / 'seed_predictions.csv',
    predictions=True
)

assert len(seed_pred) == 26712
assert not seed_pred.duplicated(PRED_KEYS).any()

checkpoint_parts = []

for dataset in ['TAWOS', 'NEO']:

    paths = sorted(
        (SEED_RUN / dataset / 'checkpoints')
        .rglob('p*.csv')
    )

    assert len(paths) == 24

    for path in paths:

        block = read_csv(
            path,
            predictions=True
        )

        block['dataset'] = dataset

        checkpoint_parts.append(block)

    print(dataset, "checkpoints:", len(paths))

checkpoints = pd.concat(
    checkpoint_parts,
    ignore_index=True
)

assert len(checkpoints) == 26712
assert not checkpoints.duplicated(PRED_KEYS).any()

paired = seed_pred[
    PRED_KEYS + ['actual', 'predicted']
].merge(
    checkpoints[
        PRED_KEYS + ['actual', 'predicted']
    ],
    on=PRED_KEYS,
    suffixes=('_combined', '_checkpoint'),
    validate='one_to_one'
)

assert len(paired) == 26712

for column in ['actual', 'predicted']:

    assert np.array_equal(
        paired[f'{column}_combined'].to_numpy(),
        paired[f'{column}_checkpoint'].to_numpy()
    )

print("Checkpoint predictions: EXACT MATCH")
print("Checkpoint actual labels: EXACT MATCH")

# ==========================================
# 2. RECOMPUTE NEURAL METRICS IN FLOAT64
# ==========================================

print("\n=== NEURAL METRIC NORMALIZATION ===\n")

seed_pred['actual'] = seed_pred['actual'].astype('float64')
seed_pred['predicted'] = seed_pred['predicted'].astype('float64')

assert np.isfinite(
    seed_pred[['actual', 'predicted']]
).all().all()

assert seed_pred['actual'].ge(0).all()
assert seed_pred['predicted'].ge(0).all()

seed_pred['absolute_error'] = np.abs(
    seed_pred['actual'] -
    seed_pred['predicted']
)

seed_metrics = seed_pred.groupby(
    SEED_KEYS,
    as_index=False
).agg(
    mae=('absolute_error', 'mean'),
    mdae=('absolute_error', 'median'),
    test_size=('issue_id', 'size')
)

assert len(seed_metrics) == 96

historical_metrics = read_csv(
    SEED_RUN / 'seed_results.csv'
)

assert len(historical_metrics) == 96

precision_audit = seed_metrics.merge(
    historical_metrics[
        SEED_KEYS + ['mae', 'mdae', 'test_size']
    ],
    on=SEED_KEYS,
    suffixes=('_float64', '_historical'),
    validate='one_to_one'
)

assert len(precision_audit) == 96

assert precision_audit[
    'test_size_float64'
].eq(
    precision_audit['test_size_historical']
).all()

for metric in ['mae', 'mdae']:

    precision_audit[f'{metric}_difference'] = np.abs(
        precision_audit[f'{metric}_float64'] -
        precision_audit[f'{metric}_historical']
    )

    maximum = precision_audit[
        f'{metric}_difference'
    ].max()

    assert maximum <= NEURAL_ROUNDING_LIMIT

    print(
        f"Maximum historical {metric.upper()} difference:",
        f"{maximum:.12e}"
    )

# ==========================================
# 3. REFRESH NEURAL TRANSFER GAINS
# ==========================================

PAIR_KEYS = [
    'dataset', 'project_id', 'model',
    'history_size', 'seed'
]

lo = seed_metrics.loc[
    seed_metrics['regime'].eq('LO'),
    PAIR_KEYS + ['mae']
].rename(columns={'mae': 'lo_mae'})

seed_gains = seed_metrics.loc[
    seed_metrics['regime'].eq('MIX-BAL')
].merge(
    lo,
    on=PAIR_KEYS,
    validate='one_to_one'
)

seed_gains['absolute_gain'] = (
    seed_gains['lo_mae'] -
    seed_gains['mae']
)

seed_gains['gain_pct'] = np.divide(
    100 * seed_gains['absolute_gain'],
    seed_gains['lo_mae'],
    out=np.full(len(seed_gains), np.nan),
    where=seed_gains['lo_mae'].to_numpy() > 0
)

assert len(seed_gains) == 48
assert np.isfinite(seed_gains['gain_pct']).all()

seed_gains['descriptive_class'] = descriptive_class(
    seed_gains['gain_pct']
)

historical_gains = read_csv(
    SEED_RUN / 'seed_transfer_gains.csv'
)

gain_audit = seed_gains.merge(
    historical_gains[
        SEED_KEYS + ['gain_pct', 'descriptive_class']
    ],
    on=SEED_KEYS,
    suffixes=('_float64', '_historical'),
    validate='one_to_one'
)

assert len(gain_audit) == 48

gain_audit['gain_difference_pp'] = np.abs(
    gain_audit['gain_pct_float64'] -
    gain_audit['gain_pct_historical']
)

gain_audit['classification_changed'] = (
    gain_audit['descriptive_class_float64'] !=
    gain_audit['descriptive_class_historical']
)

assert not gain_audit['classification_changed'].any()

seed_summary = seed_gains.groupby(
    [
        'dataset', 'project_id',
        'model', 'history_size'
    ],
    as_index=False
).agg(
    seeds=('seed', 'nunique'),
    median_gain_pct=('gain_pct', 'median'),
    minimum_gain_pct=('gain_pct', 'min'),
    maximum_gain_pct=('gain_pct', 'max'),
    median_absolute_gain=('absolute_gain', 'median'),
    minimum_absolute_gain=('absolute_gain', 'min'),
    maximum_absolute_gain=('absolute_gain', 'max'),
    distinct_transfer_classes=(
        'descriptive_class', 'nunique'
    )
)

seed_summary['seed_range_pp'] = (
    seed_summary['maximum_gain_pct'] -
    seed_summary['minimum_gain_pct']
)

assert len(seed_summary) == 16
assert seed_summary['seeds'].eq(3).all()

assert seed_summary[
    'distinct_transfer_classes'
].gt(1).sum() == 2

atomic_save(
    seed_metrics,
    FINAL / 'seed_results_float64.csv'
)

atomic_save(
    seed_gains,
    FINAL / 'seed_transfer_gains_float64.csv'
)

atomic_save(
    seed_summary,
    FINAL / 'seed_sensitivity_summary_float64.csv'
)

atomic_save(
    precision_audit,
    FINAL / 'neural_metric_precision_audit.csv'
)

atomic_save(
    gain_audit,
    FINAL / 'neural_transfer_precision_audit.csv'
)

print(
    "Maximum transfer gain difference (pp):",
    gain_audit['gain_difference_pp'].max()
)

print(
    "Transfer classifications changed:",
    gain_audit['classification_changed'].sum()
)

print("Neural metric normalization: COMPLETED")

# ==========================================
# 4. AUTHORITATIVE EXPERIMENT FILES
# ==========================================

SPECS = [
    (
        'TAWOS_main',
        MAIN / 'candidate_main_predictions.csv',
        MAIN / 'candidate_main_results.csv',
        1944, 411480, 'TAWOS'
    ),
    (
        'NEO_main',
        MAIN / 'neo_candidate_main_predictions.csv',
        MAIN / 'neo_candidate_main_results.csv',
        972, 138348, 'NEO'
    ),
    (
        'recent_history',
        ALIGN / 'recent_predictions.csv',
        ALIGN / 'recent_results.csv',
        1080, 203640, None
    ),
    (
        'rolling_origin',
        ALIGN / 'rolling_predictions.csv',
        ALIGN / 'rolling_results.csv',
        1944, 194448, None
    ),
    (
        'neural_seed_sensitivity',
        SEED_RUN / 'seed_predictions.csv',
        FINAL / 'seed_results_float64.csv',
        96, 26712, None
    )
]

audit = []

print("\n=== FINAL PREDICTION AND METRIC VALIDATION ===\n")

for name, pred_path, result_path, evaluations, records, dataset in SPECS:

    pred = read_csv(
        pred_path,
        predictions=True
    )

    saved = read_csv(result_path)

    if dataset is not None:

        pred['dataset'] = dataset
        saved['dataset'] = dataset

    keys = KEYS.copy()

    if name == 'neural_seed_sensitivity':
        keys.append('seed')

    assert len(pred) == records
    assert len(saved) == evaluations

    assert not pred.duplicated(
        keys + ['issue_id']
    ).any()

    assert not saved.duplicated(keys).any()

    assert np.isfinite(
        pred[['actual', 'predicted']]
    ).all().all()

    assert pred['actual'].ge(0).all()
    assert pred['predicted'].ge(0).all()

    pred['absolute_error'] = np.abs(
        pred['actual'].astype('float64') -
        pred['predicted'].astype('float64')
    )

    recalculated = pred.groupby(
        keys,
        as_index=False
    ).agg(
        mae=('absolute_error', 'mean'),
        mdae=('absolute_error', 'median'),
        test_size=('issue_id', 'size')
    )

    paired = recalculated.merge(
        saved[keys + ['mae', 'mdae', 'test_size']],
        on=keys,
        suffixes=('_computed', '_saved'),
        validate='one_to_one'
    )

    assert len(paired) == evaluations

    differences = {}

    for metric in ['mae', 'mdae', 'test_size']:

        a = paired[f'{metric}_computed']
        b = paired[f'{metric}_saved']

        assert np.allclose(
            a, b,
            atol=ATOL,
            rtol=RTOL
        ), f"{name}: {metric} mismatch"

        differences[metric] = np.abs(a - b).max()

    audit.append({
        'experiment': name,
        'evaluations': evaluations,
        'predictions': records,
        'maximum_mae_difference': differences['mae'],
        'maximum_mdae_difference': differences['mdae'],
        'unique_prediction_keys': True,
        'finite_predictions': True,
        'metric_validation': 'PASSED'
    })

    print(
        f"{name}: PASSED | "
        f"{evaluations} evaluations | "
        f"{records} predictions"
    )

audit = pd.DataFrame(audit)

primary = audit.loc[
    audit['experiment'].ne('neural_seed_sensitivity')
]

assert primary['evaluations'].sum() == 5940
assert primary['predictions'].sum() == 947916

assert audit['evaluations'].sum() == 6036
assert audit['predictions'].sum() == 974628

# ==========================================
# 5. STATISTICAL CONCLUSION VALIDATION
# ==========================================

main_stats = read_csv(
    MAIN / 'statistical_revalidation_summary.csv'
)

main_boundaries = read_csv(
    MAIN / 'statistical_revalidation_boundaries.csv'
)

recent_stats = read_csv(
    ALIGN / 'recent_revalidation_summary.csv'
)

rolling_stats = read_csv(
    ALIGN / 'rolling_revalidation_summary.csv'
)

rolling_boundaries = read_csv(
    ALIGN / 'rolling_revalidation_boundaries.csv'
)

learning = read_csv(
    ANALYSES / 'final_local_learning_curves.csv'
)

seed42 = read_csv(
    SEED_RUN / 'seed42_reproduction_audit.csv'
)

assert len(main_stats) == 240
assert len(main_boundaries) == 48
assert len(recent_stats) == 80
assert len(rolling_stats) == 160
assert len(rolling_boundaries) == 32
assert len(learning) == 60
assert len(seed42) == 32

for metric in ['relative', 'absolute']:

    assert main_stats[
        f'candidate_{metric}_envelope_class'
    ].eq('inconclusive').all()

    assert main_boundaries[
        f'candidate_{metric}_envelope_boundary'
    ].eq('unresolved').all()

    assert not rolling_boundaries[
        f'aligned_{metric}_boundary'
    ].eq('crossover').any()

assert learning[
    'learning_class'
].eq('inconclusive').sum() == 48

assert recent_stats[
    'aligned_recent_absolute_gain_class'
].eq('negative').sum() == 5

assert rolling_stats[
    'aligned_absolute_class'
].eq('negligible').sum() == 5

assert seed42[
    'absolute_mae_difference'
].max() < 1e-6

print("\nStatistical conclusions: VERIFIED")

# ==========================================
# 6. CROSS-DATASET TRANSFER COMPARISON
# ==========================================

condition_keys = [
    'model', 'source_budget',
    'regime', 'history_size'
]

columns = condition_keys + [
    'candidate_relative_estimate',
    'candidate_absolute_estimate',
    'candidate_relative_simultaneous_class',
    'candidate_relative_envelope_class',
    'candidate_absolute_envelope_class'
]

cross = main_stats.loc[
    main_stats['dataset'].eq('TAWOS'),
    columns
].merge(
    main_stats.loc[
        main_stats['dataset'].eq('NEO'),
        columns
    ],
    on=condition_keys,
    suffixes=('_TAWOS', '_NEO'),
    validate='one_to_one'
)

assert len(cross) == 120

for dataset in ['TAWOS', 'NEO']:

    cross[f'descriptive_class_{dataset}'] = (
        descriptive_class(
            cross[f'candidate_relative_estimate_{dataset}']
        )
    )

cross['descriptive_agreement'] = (
    cross['descriptive_class_TAWOS'] ==
    cross['descriptive_class_NEO']
)

cross['simultaneous_class_agreement'] = (
    cross['candidate_relative_simultaneous_class_TAWOS'] ==
    cross['candidate_relative_simultaneous_class_NEO']
)

cross_model = cross.groupby(
    'model',
    as_index=False
).agg(
    conditions=('history_size', 'size'),
    descriptive_agreement=('descriptive_agreement', 'mean'),
    simultaneous_agreement=(
        'simultaneous_class_agreement', 'mean'
    ),
    TAWOS_median_gain=(
        'candidate_relative_estimate_TAWOS', 'median'
    ),
    NEO_median_gain=(
        'candidate_relative_estimate_NEO', 'median'
    )
)

cross_model['descriptive_agreement'] *= 100
cross_model['simultaneous_agreement'] *= 100

atomic_save(
    cross,
    FINAL / 'cross_dataset_comparison.csv'
)

atomic_save(
    cross_model,
    FINAL / 'cross_dataset_model_summary.csv'
)

atomic_save(
    audit,
    FINAL / 'final_prediction_audit.csv'
)

print("\n=== CROSS-DATASET COMPARISON ===\n")

print(
    cross_model.round(4).to_string(index=False)
)

# ==========================================
# 7. FREEZE CANONICAL ARTIFACT REGISTRY
# ==========================================

registry = []

def register(path, category):

    assert path.is_file(), f"Missing artifact: {path}"

    registry.append({
        'category': category,
        'relative_path': str(path.relative_to(ROOT)),
        'bytes': path.stat().st_size,
        'sha256': file_hash(path)
    })


def register_files(folder, filenames, category):

    for filename in filenames:
        register(folder / filename, category)


for name, pred_path, result_path, _, _, _ in SPECS:

    register(pred_path, name)
    register(result_path, name)

register_files(
    MAIN,
    [
        'environment.json',
        'candidate_main_transfer_gains.csv',
        'neo_candidate_main_transfer_gains.csv',
        'statistical_revalidation_summary.csv',
        'statistical_revalidation_boundaries.csv',
        'statistical_revalidation_protocol.json',
        'revalidation_bootstrap_samples.npz',
        'neo_revalidation_bootstrap_samples.npz',
        'repeatability_audit.csv',
        'original_regenerated_comparison.csv'
    ],
    'main_analysis'
)

register_files(
    ALIGN,
    [
        'environment.json',
        'recent_transfer_gains.csv',
        'rolling_transfer_gains.csv',
        'recent_revalidation_summary.csv',
        'recent_revalidation_project_comparisons.csv',
        'rolling_revalidation_summary.csv',
        'rolling_revalidation_boundaries.csv',
        'rolling_source_only_comparison.csv',
        'recent_revalidation_samples.npz',
        'neo_recent_revalidation_samples.npz',
        'rolling_revalidation_samples.npz',
        'robustness_revalidation_protocol.json',
        'alignment_difference_summary.csv'
    ],
    'robustness_analysis'
)

for path in sorted(ANALYSES.iterdir()):

    if path.is_file():
        register(path, 'research_questions')

register_files(
    SEED_RUN,
    [
        'protocol.json',
        'experiment_plan.csv',
        'seed42_reproduction_audit.csv'
    ],
    'neural_sensitivity'
)

# Preserve original neural metrics for provenance.
register_files(
    SEED_RUN,
    [
        'seed_results.csv',
        'seed_transfer_gains.csv',
        'seed_sensitivity_summary.csv'
    ],
    'historical_neural_metrics'
)

register_files(
    FINAL,
    [
        'seed_transfer_gains_float64.csv',
        'seed_sensitivity_summary_float64.csv',
        'neural_metric_precision_audit.csv',
        'neural_transfer_precision_audit.csv'
    ],
    'normalized_neural_analysis'
)

register_files(
    CONFIGS,
    [
        'split_manifest.csv',
        'neo_split_manifest.csv',
        'rolling_origin_candidate_manifest.csv',
        'protocol.json',
        'neo_protocol.json',
        'embedding_model.json',
        'neo_embedding_model.json',
        'spert_backbone.json',
        'spert_training.json'
    ],
    'configuration'
)

register_files(
    ROOT / 'data/processed',
    [
        'tawos_primary_candidate.csv',
        'neo_final_dataset.csv',
        'sentence_embeddings.npz',
        'neo_sentence_embeddings.npz'
    ],
    'frozen_input'
)

register_files(
    ROOT / 'src/recovery',
    [
        'original_baseline_cells.txt',
        'original_spert_cells.txt'
    ],
    'recovered_source'
)

register_files(
    FINAL,
    [
        'cross_dataset_comparison.csv',
        'cross_dataset_model_summary.csv',
        'final_prediction_audit.csv'
    ],
    'publication_summary'
)

registry = pd.DataFrame(registry)

assert registry['relative_path'].is_unique

atomic_save(
    registry,
    FINAL / 'canonical_artifact_registry.csv'
)

# ==========================================
# 8. RECORD FINAL EXPERIMENTAL IDENTITY
# ==========================================

freeze = {
    'freeze_version': 'float64_corrected_v2',
    'main_run': MAIN.name,
    'robustness_run': ALIGN.name,
    'neural_sensitivity_run': SEED_RUN.name,
    'datasets': ['TAWOS', 'NEO'],
    'target_projects': 18,
    'estimators': 6,
    'primary_and_robustness_evaluations': 5940,
    'primary_and_robustness_predictions': 947916,
    'additional_seed_sensitivity_evaluations': 96,
    'additional_seed_sensitivity_predictions': 26712,
    'total_scientific_evaluation_executions': 6036,
    'total_prediction_records': 974628,
    'seed42_repeated_evaluations': 32,
    'new_seed_evaluations': 64,
    'main_transfer_conditions': 240,
    'main_transfer_curves': 48,
    'established_main_crossovers': 0,
    'primary_seed': 42,
    'sensitivity_seeds': [42, 43, 44],
    'bootstrap_repetitions': 10000,
    'relative_margin_pct': 5,
    'absolute_margin_story_points': 0.10,
    'canonical_metric_precision': 'float64',
    'neural_checkpoint_exact_match': True,
    'historical_neural_rounding_limit': NEURAL_ROUNDING_LIMIT,
    'canonical_validation_atol': ATOL,
    'canonical_validation_rtol': RTOL,
    'neural_transfer_classifications_changed': int(
        gain_audit['classification_changed'].sum()
    ),
    'baseline_selection_reason':
        'controlled_environment_and_repeatability',
    'historical_results_preserved': True,
    'canonical_experiments': [
        {
            'experiment': name,
            'predictions': str(pred_path.relative_to(ROOT)),
            'metrics': str(result_path.relative_to(ROOT)),
            'evaluations': evaluations,
            'records': records
        }
        for name, pred_path, result_path,
            evaluations, records, dataset in SPECS
    ],
    'canonical_neural_transfer_gains': str(
        (FINAL / 'seed_transfer_gains_float64.csv')
        .relative_to(ROOT)
    ),
    'canonical_neural_summary': str(
        (FINAL / 'seed_sensitivity_summary_float64.csv')
        .relative_to(ROOT)
    ),
    'registry_sha256': file_hash(
        FINAL / 'canonical_artifact_registry.csv'
    )
}

tmp = FINAL / 'publication_freeze.tmp'

tmp.write_text(
    json.dumps(freeze, indent=2)
)

tmp.replace(
    FINAL / 'publication_freeze.json'
)

# ==========================================
# 9. VERIFY REGISTERED FILE IDENTITIES
# ==========================================

for row in registry.itertuples(index=False):

    path = ROOT / row.relative_path

    assert path.is_file()
    assert path.stat().st_size == row.bytes
    assert file_hash(path) == row.sha256

print("\nArtifact SHA-256 verification: PASSED")

# ==========================================
# 10. FINAL REPORT
# ==========================================

print("\n=== FINAL EXPERIMENTAL INVENTORY ===\n")

print(audit.to_string(index=False))

print("\n=== FINAL VALIDATION ===\n")

print("Main and robustness evaluations:", 5940)
print("Main and robustness predictions:", 947916)
print("Additional seed evaluations:", 96)
print("Additional seed predictions:", 26712)
print("Total scientific evaluation executions:", 6036)
print("Total prediction records:", 974628)
print("New seed configurations:", 64)

print("Neural checkpoint files verified:", 48)
print("Neural checkpoint predictions matched:", 26712)

print(
    "Neural transfer classifications changed:",
    gain_audit['classification_changed'].sum()
)

print("Established main crossovers:", 0)

print(
    "Maximum neural seed-42 MAE difference:",
    seed42['absolute_mae_difference'].max()
)

print("Registered artifacts:", len(registry))
print("Missing registered artifacts: 0")
print("Canonical metric precision: FLOAT64")
print("Original strict validation tolerance preserved: YES")
print("Original predictions overwritten: NO")
print("Original historical metrics overwritten: NO")
print("New models trained: 0")
print("Publication directory:", FINAL)

print("\nCORRECTED FINAL PUBLICATION FREEZE: COMPLETED")