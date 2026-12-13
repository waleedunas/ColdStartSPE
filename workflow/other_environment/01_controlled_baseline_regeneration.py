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


import ast
import re
import json
import hashlib
import platform
import warnings

import pandas as pd
import numpy as np
import scipy
import sklearn

from pathlib import Path

from threadpoolctl import threadpool_info, threadpool_limits

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.svm import LinearSVR
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error
)



ROOT = Path(str(_REPLICATION_ROOT))
RESULTS = ROOT / 'results'
PROCESSED = ROOT / 'data/processed'
CONFIGS = ROOT / 'configs'
RECOVERY = ROOT / 'src/recovery'

ATOL = 1e-5
RTOL = 1e-5

HISTORY_GRID = [10, 25, 50, 100, 200]

MODELS = [
    'Median',
    'TFIDF_Ridge',
    'TFIDF_SVR',
    'Embedding_Ridge'
]

KEYS = [
    'dataset',
    'project_id',
    'model',
    'history_size',
    'regime',
    'source_budget'
]

DATASETS = {
    'TAWOS': {
        'data': 'tawos_primary_candidate.csv',
        'manifest': 'split_manifest.csv',
        'embeddings': 'sentence_embeddings.npz',
        'predictions': 'main_predictions.csv',
        'projects': 12,
        'records': 14610
    },
    'NEO': {
        'data': 'neo_final_dataset.csv',
        'manifest': 'neo_split_manifest.csv',
        'embeddings': 'neo_sentence_embeddings.npz',
        'predictions': 'neo_main_predictions.csv',
        'projects': 6,
        'records': 4577
    }
}

# ==========================================
# 1. RESTORE ORIGINAL IMPLEMENTATIONS
# ==========================================

source_path = (
    RECOVERY / 'original_baseline_cells.txt'
)

source_text = source_path.read_text(
    encoding='utf-8'
)

parts = re.split(
    r'(?m)^={70}\n'
    r'ORIGINAL NOTEBOOK CELL INDEX: (\d+)\n'
    r'EXECUTION COUNT: [^\n]*\n'
    r'={70}\n',
    source_text
)

cells = {
    int(parts[i]): parts[i + 1].strip()
    for i in range(1, len(parts), 2)
}

common = {
    'pd': pd,
    'np': np,
    'warnings': warnings,
    'TfidfVectorizer': TfidfVectorizer,
    'Ridge': Ridge,
    'LinearSVR': LinearSVR,
    'ConvergenceWarning': ConvergenceWarning,
    'mean_absolute_error': mean_absolute_error,
    'median_absolute_error': median_absolute_error,
    'SEED': 42
}

tawos_ns = common.copy()
neo_ns = common.copy()
neo_emb_ns = common.copy()

def restore(index, names, namespace):

    tree = ast.parse(cells[index])

    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in names
    ]

    assert {f.name for f in functions} == set(names)

    module = ast.Module(
        body=functions,
        type_ignores=[]
    )

    exec(
        compile(
            ast.fix_missing_locations(module),
            f'original_cell_{index}',
            'exec'
        ),
        namespace
    )

restore(
    23,
    ['weighted_median', 'evaluate'],
    tawos_ns
)

restore(
    25,
    ['evaluate_svr'],
    tawos_ns
)

restore(
    29,
    ['evaluate_embedding'],
    tawos_ns
)

restore(
    73,
    ['training_weights', 'weighted_median', 'fit_predict'],
    neo_ns
)

restore(
    74,
    ['training_weights'],
    neo_emb_ns
)

print("=== CONTROLLED BASELINE REGENERATION ===\n")
print("Original implementations: RESTORED")

# ==========================================
# 2. FREEZE ENVIRONMENT AND INPUT IDENTITY
# ==========================================

def sha256(path):

    digest = hashlib.sha256()

    with open(path, 'rb') as f:

        for block in iter(
            lambda: f.read(1024**2), b''
        ):

            digest.update(block)

    return digest.hexdigest()


with threadpool_limits(limits=1):

    numerical_environment = threadpool_info()

run_config = {
    'pipeline_version': 'controlled_regeneration_v1',
    'python': platform.python_version(),
    'platform': platform.platform(),
    'numpy': np.__version__,
    'pandas': pd.__version__,
    'scipy': scipy.__version__,
    'sklearn': sklearn.__version__,
    'numerical_threads': 1,
    'threadpools': numerical_environment,
    'seed': 42,
    'models': MODELS,
    'history_grid': HISTORY_GRID,
    'source_budget': 2000,
    'atol': ATOL,
    'rtol': RTOL,
    'original_source_sha256': sha256(source_path),
    'mixed_training_order': {
        'TAWOS': 'source_then_target',
        'NEO': 'target_then_source'
    },
    'input_files': {}
}

for dataset, cfg in DATASETS.items():

    run_config['input_files'][dataset] = {
        'data': sha256(PROCESSED / cfg['data']),
        'manifest': sha256(CONFIGS / cfg['manifest']),
        'embeddings': sha256(
            PROCESSED / cfg['embeddings']
        ),
        'original_predictions': sha256(
            RESULTS / cfg['predictions']
        )
    }

run_id = hashlib.sha256(
    json.dumps(
        run_config,
        sort_keys=True
    ).encode()
).hexdigest()[:16]

OUTPUT = (
    RESULTS / 'controlled_regeneration' / run_id
)

JOBS = OUTPUT / 'checkpoints'

JOBS.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    OUTPUT / 'environment.json',
    'w'
) as f:

    json.dump(
        run_config,
        f,
        indent=2
    )

print("Run identity:", run_id)
print("Scikit-learn:", sklearn.__version__)
print("Numerical threads: 1")
print("Output directory:", OUTPUT)

def atomic_save(frame, path):

    temp = path.with_suffix('.tmp')

    frame.to_csv(temp, index=False)
    temp.replace(path)

# ==========================================
# 3. ORIGINAL TRAINING FUNCTIONS
# ==========================================

def run_job(
    dataset, train, test, pid, n,
    regime, budget, embeddings
):

    outputs = []

    if dataset == 'TAWOS':

        tawos_ns.update({
            'results': [],
            'predictions': [],
            'svr_results': [],
            'svr_predictions': [],
            'embedding_results': [],
            'embedding_predictions': []
        })

        tawos_ns['evaluate'](
            train, test, pid, n, regime, budget
        )

        tawos_ns['evaluate_svr'](
            train, test, pid, n, regime, budget
        )

        tawos_ns['evaluate_embedding'](
            train, test, pid, n, regime, budget
        )

        result = pd.concat([
            pd.DataFrame(tawos_ns['predictions']),
            *tawos_ns['svr_predictions'],
            *tawos_ns['embedding_predictions']
        ], ignore_index=True)

        svr_warning = not tawos_ns[
            'svr_results'
        ][0]['converged']

        result['convergence_warning'] = (
            result['model'].eq('TFIDF_SVR') &
            svr_warning
        )

    else:

        for model in [
            'Median',
            'TFIDF_Ridge',
            'TFIDF_SVR'
        ]:

            predicted, warning = neo_ns[
                'fit_predict'
            ](
                train, test, pid, regime, model
            )

            outputs.append(pd.DataFrame({
                'model': model,
                'issue_id': test['issue_id'].to_numpy(),
                'actual': test['storypoint'].to_numpy(float),
                'predicted': predicted,
                'convergence_warning': warning
            }))

        # Preserve the original NEO embedding
        # fitting sequence and weight calculation.

        X_train = embeddings[
            train['embedding_row'].to_numpy()
        ]

        X_test = embeddings[
            test['embedding_row'].to_numpy()
        ]

        weights = neo_emb_ns[
            'training_weights'
        ](train, pid, regime)

        estimator = Ridge(
            alpha=1.0,
            solver='lsqr'
        )

        estimator.fit(
            X_train,
            train['storypoint'].to_numpy(float),
            sample_weight=weights
        )

        predicted = np.maximum(
            estimator.predict(X_test),
            0
        )

        outputs.append(pd.DataFrame({
            'model': 'Embedding_Ridge',
            'issue_id': test['issue_id'].to_numpy(),
            'actual': test['storypoint'].to_numpy(float),
            'predicted': predicted,
            'convergence_warning': False
        }))

        result = pd.concat(
            outputs,
            ignore_index=True
        )

    result['dataset'] = dataset
    result['project_id'] = pid
    result['history_size'] = n
    result['regime'] = regime
    result['source_budget'] = budget

    result['training_size'] = len(train)
    result['test_size'] = len(test)

    result['issue_id'] = (
        result['issue_id'].astype(str)
    )

    result['predicted'] = (
        result['predicted'].astype(float)
    )

    result['absolute_error'] = np.abs(
        result['actual'] -
        result['predicted']
    )

    assert np.isfinite(
        result['predicted']
    ).all()

    assert result['predicted'].ge(0).all()

    assert len(result) == 4 * len(test)

    return result


# ==========================================
# 4. VALIDATE PROJECT CHECKPOINT
# ==========================================

def validate_checkpoint(
    block, jobs, test, dataset, pid
):

    assert block['dataset'].eq(dataset).all()
    assert block['project_id'].eq(pid).all()

    assert len(block) == (
        108 * len(test)
    )

    assert not block.duplicated(
        KEYS + ['issue_id']
    ).any()

    expected = {
        (model, n, regime, budget): len(train)
        for n, regime, budget, train in jobs
        for model in MODELS
    }

    cols = [
        'model',
        'history_size',
        'regime',
        'source_budget'
    ]

    observed = set(
        block[cols].itertuples(
            index=False,
            name=None
        )
    )

    assert observed == set(expected)

    actual = test.copy()
    actual['issue_id'] = (
        actual['issue_id'].astype(str)
    )

    actual = actual.set_index(
        'issue_id'
    )['storypoint']

    for condition, group in block.groupby(cols):

        assert len(group) == len(test)
        assert set(group['issue_id']) == set(actual.index)

        assert group['training_size'].eq(
            expected[condition]
        ).all()

        assert np.allclose(
            group['actual'],
            actual.loc[group['issue_id']]
        )

    assert np.isfinite(
        block['predicted']
    ).all()

    assert block['predicted'].ge(0).all()


# ==========================================
# 5. REGENERATE ALL BASELINE CONDITIONS
# ==========================================

prediction_parts = []
original_parts = []
repeat_records = []

completed = 0

with threadpool_limits(limits=1):

    for dataset, cfg in DATASETS.items():

        print("\nDATASET:", dataset)

        if dataset == 'TAWOS':

            data = pd.read_csv(
                PROCESSED / cfg['data'],
                parse_dates=[
                    'effective_estimation_date'
                ]
            )

            manifest = pd.read_csv(
                CONFIGS / cfg['manifest']
            )

            separator = ' '

        else:

            data = pd.read_csv(
                PROCESSED / cfg['data'],
                dtype={'issue_id': str}
            )

            manifest = pd.read_csv(
                CONFIGS / cfg['manifest'],
                dtype={'issue_id': str}
            )

            separator = '\n'

        assert len(data) == cfg['records']
        assert data['issue_id'].is_unique

        data['text'] = (
            data['title'].fillna('') +
            separator +
            data['description'].fillna('')
        )

        data['effective_estimation_date'] = pd.to_datetime(
            data['effective_estimation_date'],
            format='mixed',
            utc=True
        )

        with np.load(
            PROCESSED / cfg['embeddings']
        ) as cache:

            embeddings = cache['embeddings']
            embedding_ids = cache['issue_ids']

        assert embeddings.shape == (
            len(data), 384
        )

        assert np.isfinite(embeddings).all()

        if dataset == 'TAWOS':

            tawos_ns['embeddings'] = embeddings

            tawos_ns['embedding_index'] = pd.Series(
                np.arange(len(embeddings)),
                index=embedding_ids
            )

            assert set(embedding_ids) == set(
                data['issue_id']
            )

        else:

            assert np.array_equal(
                embedding_ids.astype(str),
                data['issue_id'].to_numpy(str)
            )

            data['embedding_row'] = np.arange(
                len(data)
            )

        data = data.set_index(
            'issue_id',
            drop=False
        )

        targets = sorted(
            manifest['target_project'].unique()
        )

        assert len(targets) == cfg['projects']

        def get_split(pid, role):

            ids = manifest.loc[
                manifest['target_project'].eq(pid) &
                manifest['role'].eq(role)
            ].sort_values('order')['issue_id']

            return data.loc[ids].copy()

        for pid in targets:

            local = get_split(pid, 'local')
            test = get_split(pid, 'test')

            sources = {
                'all': get_split(pid, 'source_all'),
                'fixed': get_split(pid, 'source_fixed')
            }

            assert len(local) >= 200
            assert len(sources['fixed']) == 2000

            jobs = []

            for budget, source in sources.items():

                jobs.append((
                    0, 'SO', budget, source
                ))

            for n in HISTORY_GRID:

                history = local.head(n).copy()

                jobs.append((
                    n, 'LO', 'none', history
                ))

                for budget, source in sources.items():

                    if dataset == 'TAWOS':

                        mixed = pd.concat([
                            source, history
                        ])

                    else:

                        mixed = pd.concat([
                            history, source
                        ])

                    jobs.extend([
                        (n, 'MIX', budget, mixed),
                        (n, 'MIX-BAL', budget, mixed)
                    ])

            assert len(jobs) == 27

            cutoff = test[
                'effective_estimation_date'
            ].min()

            test_ids = set(test['issue_id'])
            test_hashes = set(test['text_hash'])

            for n, regime, budget, train in jobs:

                assert train['issue_id'].is_unique

                assert not (
                    set(train['issue_id']) & test_ids
                )

                assert not (
                    set(train['text_hash']) & test_hashes
                )

                assert train[
                    'effective_estimation_date'
                ].lt(cutoff).all()

            checkpoint = JOBS / (
                f'{dataset}_p{pid}.csv'
            )

            if checkpoint.exists():

                block = pd.read_csv(
                    checkpoint,
                    dtype={'issue_id': str},
                    float_precision='round_trip'
                )

                status = 'RESTORED'

            else:

                parts = []

                for n, regime, budget, train in jobs:

                    parts.append(run_job(
                        dataset,
                        train,
                        test,
                        pid,
                        n,
                        regime,
                        budget,
                        embeddings
                    ))

                block = pd.concat(
                    parts,
                    ignore_index=True
                )

                status = 'COMPLETED'

            validate_checkpoint(
                block, jobs, test,
                dataset, pid
            )

            # ==================================
            # Repeatability test:
            # One predetermined mixed condition
            # per project, covering all 4 models.
            # ==================================

            repeat_job = next(
                job for job in jobs
                if job[:3] == (
                    10, 'MIX-BAL', 'fixed'
                )
            )

            n, regime, budget, train = repeat_job

            repeated = run_job(
                dataset, train, test,
                pid, n, regime, budget,
                embeddings
            )

            previous = block.loc[
                block['history_size'].eq(n) &
                block['regime'].eq(regime) &
                block['source_budget'].eq(budget)
            ]

            pair = previous.merge(
                repeated,
                on=KEYS + ['issue_id'],
                suffixes=('_first', '_repeat'),
                validate='one_to_one'
            )

            assert len(pair) == 4 * len(test)

            for model, group in pair.groupby('model'):

                a = group['predicted_first']
                b = group['predicted_repeat']

                repeat_records.append({
                    'dataset': dataset,
                    'project_id': pid,
                    'model': model,
                    'history_size': n,
                    'regime': regime,
                    'source_budget': budget,
                    'maximum_difference':
                        np.abs(a - b).max(),
                    'repeatability_pass': bool(
                        np.allclose(
                            a, b,
                            atol=ATOL,
                            rtol=RTOL
                        )
                    )
                })

            atomic_save(
                block,
                checkpoint
            )

            prediction_parts.append(block)

            completed += 108

            print(
                f"{dataset} | Project {pid} | "
                f"{status} | {completed}/1944",
                flush=True
            )

        original = pd.read_csv(
            RESULTS / cfg['predictions'],
            dtype={'issue_id': str},
            usecols=[
                'project_id', 'model',
                'history_size', 'regime',
                'source_budget', 'issue_id',
                'actual', 'predicted'
            ]
        )

        original = original.loc[
            original['model'].isin(MODELS)
        ].copy()

        original['dataset'] = dataset

        original_parts.append(original)

# ==========================================
# 6. CONSOLIDATE AND VERIFY REGENERATION
# ==========================================

predictions = pd.concat(
    prediction_parts,
    ignore_index=True
)

original = pd.concat(
    original_parts,
    ignore_index=True
)

repeatability = pd.DataFrame(
    repeat_records
)

assert len(predictions) == 366552
assert len(original) == 366552
assert len(repeatability) == 72

assert not predictions.duplicated(
    KEYS + ['issue_id']
).any()

paired = original.merge(
    predictions,
    on=KEYS + ['issue_id'],
    suffixes=('_original', '_regenerated'),
    validate='one_to_one'
)

assert len(paired) == 366552

assert np.allclose(
    paired['actual_original'],
    paired['actual_regenerated']
)

paired['prediction_difference'] = np.abs(
    paired['predicted_original'] -
    paired['predicted_regenerated']
)

for version in ['original', 'regenerated']:

    paired[f'error_{version}'] = np.abs(
        paired[f'actual_{version}'] -
        paired[f'predicted_{version}']
    )

comparison = paired.groupby(
    KEYS,
    as_index=False
).agg(
    test_size=('issue_id', 'size'),
    original_mae=('error_original', 'mean'),
    regenerated_mae=('error_regenerated', 'mean'),
    original_mdae=('error_original', 'median'),
    regenerated_mdae=('error_regenerated', 'median'),
    max_prediction_difference=(
        'prediction_difference', 'max'
    ),
    mean_prediction_difference=(
        'prediction_difference', 'mean'
    ),
    convergence_warning=(
        'convergence_warning', 'max'
    )
)

assert len(comparison) == 1944

comparison['absolute_mae_difference'] = np.abs(
    comparison['regenerated_mae'] -
    comparison['original_mae']
)

comparison['mae_difference_above_010'] = (
    comparison['absolute_mae_difference'].gt(0.10)
)

# ==========================================
# 7. COMPARE SCIENTIFIC TRANSFER EFFECTS
# ==========================================

def build_gains(frame, version):

    mae = f'{version}_mae'

    local = frame.loc[
        frame['regime'].eq('LO'),
        [
            'dataset',
            'project_id',
            'model',
            'history_size',
            mae
        ]
    ].rename(columns={
        mae: 'lo_mae'
    })

    mixed = frame.loc[
        frame['regime'].isin([
            'MIX', 'MIX-BAL'
        ])
    ].merge(
        local,
        on=[
            'dataset',
            'project_id',
            'model',
            'history_size'
        ],
        validate='many_to_one'
    )

    mixed['absolute_gain'] = (
        mixed['lo_mae'] - mixed[mae]
    )

    mixed['gain_pct'] = np.divide(
        100 * mixed['absolute_gain'],
        mixed['lo_mae'],
        out=np.full(len(mixed), np.nan),
        where=mixed['lo_mae'].to_numpy() > 0
    )

    return mixed[
        KEYS + [
            'lo_mae',
            'absolute_gain',
            'gain_pct'
        ]
    ]


old_gains = build_gains(
    comparison,
    'original'
)

new_gains = build_gains(
    comparison,
    'regenerated'
)

assert len(old_gains) == 1440
assert len(new_gains) == 1440

gain_comparison = old_gains.merge(
    new_gains,
    on=KEYS,
    suffixes=('_original', '_regenerated'),
    validate='one_to_one'
)

gain_comparison['relative_change_pp'] = (
    gain_comparison['gain_pct_regenerated'] -
    gain_comparison['gain_pct_original']
)

gain_comparison['absolute_change'] = (
    gain_comparison['absolute_gain_regenerated'] -
    gain_comparison['absolute_gain_original']
)

condition_keys = [
    'dataset',
    'model',
    'source_budget',
    'regime',
    'history_size'
]

condition_comparison = gain_comparison.groupby(
    condition_keys,
    as_index=False
).agg(
    original_median_gain_pct=(
        'gain_pct_original', 'median'
    ),
    regenerated_median_gain_pct=(
        'gain_pct_regenerated', 'median'
    ),
    original_median_absolute_gain=(
        'absolute_gain_original', 'median'
    ),
    regenerated_median_absolute_gain=(
        'absolute_gain_regenerated', 'median'
    )
)

assert len(condition_comparison) == 160

def descriptive_class(value):

    if not np.isfinite(value):
        return 'undefined'

    if value > 5:
        return 'positive'

    if value < -5:
        return 'negative'

    return 'within_margin'

for version in ['original', 'regenerated']:

    condition_comparison[
        f'{version}_class'
    ] = condition_comparison[
        f'{version}_median_gain_pct'
    ].map(descriptive_class)

condition_comparison['class_changed'] = (
    condition_comparison['original_class'] !=
    condition_comparison['regenerated_class']
)

condition_comparison['median_gain_change_pp'] = (
    condition_comparison['regenerated_median_gain_pct'] -
    condition_comparison['original_median_gain_pct']
)

# ==========================================
# 8. MODEL-LEVEL SUMMARIES
# ==========================================

model_summary = comparison.groupby(
    ['dataset', 'model'],
    as_index=False
).agg(
    evaluations=('original_mae', 'size'),
    median_mae_difference=(
        'absolute_mae_difference', 'median'
    ),
    maximum_mae_difference=(
        'absolute_mae_difference', 'max'
    ),
    maximum_prediction_difference=(
        'max_prediction_difference', 'max'
    ),
    differences_above_010=(
        'mae_difference_above_010', 'sum'
    )
)

transfer_summary = condition_comparison.groupby(
    ['dataset', 'model'],
    as_index=False
).agg(
    conditions=('class_changed', 'size'),
    changed_classes=('class_changed', 'sum'),
    original_median_gain=(
        'original_median_gain_pct', 'median'
    ),
    regenerated_median_gain=(
        'regenerated_median_gain_pct', 'median'
    )
)

# ==========================================
# 9. SAVE SEPARATE CANDIDATE RESULTS
# ==========================================

predictions['absolute_error'] = np.abs(
    predictions['actual'] -
    predictions['predicted']
)

regenerated_results = predictions.groupby(
    KEYS,
    as_index=False
).agg(
    training_size=('training_size', 'first'),
    test_size=('issue_id', 'size'),
    mae=('absolute_error', 'mean'),
    mdae=('absolute_error', 'median'),
    convergence_warning=(
        'convergence_warning', 'max'
    )
)

outputs = {
    'baseline_predictions.csv': predictions,
    'baseline_results.csv': regenerated_results,
    'baseline_transfer_gains.csv': new_gains,
    'original_regenerated_comparison.csv': comparison,
    'transfer_gain_comparison.csv': gain_comparison,
    'condition_comparison.csv': condition_comparison,
    'repeatability_audit.csv': repeatability,
    'model_difference_summary.csv': model_summary,
    'transfer_difference_summary.csv': transfer_summary
}

for filename, frame in outputs.items():

    atomic_save(
        frame,
        OUTPUT / filename
    )

# ==========================================
# 10. FINAL REPORT
# ==========================================

print("\n=== REGENERATION DIFFERENCES BY MODEL ===\n")

print(
    model_summary.round(8).to_string(index=False)
)

print("\n=== TRANSFER EFFECT COMPARISON ===\n")

print(
    transfer_summary.round(4).to_string(index=False)
)

print("\n=== CHANGED DESCRIPTIVE TRANSFER CLASSES ===\n")

changed = condition_comparison.loc[
    condition_comparison['class_changed']
]

if changed.empty:

    print("None")

else:

    print(changed[[
        'dataset',
        'model',
        'source_budget',
        'regime',
        'history_size',
        'original_median_gain_pct',
        'regenerated_median_gain_pct',
        'original_class',
        'regenerated_class'
    ]].round(4).to_string(index=False))

print("\n=== CONTROLLED REPEATABILITY ===\n")

print(repeatability.groupby([
    'dataset', 'model'
]).agg(
    checks=('repeatability_pass', 'size'),
    passed=('repeatability_pass', 'sum'),
    maximum_difference=('maximum_difference', 'max')
).to_string())

print("\n=== FINAL VALIDATION ===\n")

print("Regenerated evaluations:",
      len(regenerated_results))

print("Regenerated predictions:",
      len(predictions))

print("Paired transfer comparisons:",
      len(gain_comparison))

print("Transfer conditions compared:",
      len(condition_comparison))

print("Changed descriptive classes:",
      condition_comparison['class_changed'].sum())

print("MAE differences exceeding 0.10:",
      comparison['mae_difference_above_010'].sum())

print("Repeatability checks:",
      len(repeatability))

print("Repeatability passes:",
      repeatability['repeatability_pass'].sum())

print("Convergence warnings:",
      regenerated_results['convergence_warning'].sum())

print("Original predictions overwritten: NO")
print("Original tolerance changed: NO")

print("Output directory:", OUTPUT)

if repeatability['repeatability_pass'].all():

    print("\nCONTROLLED BASELINE REGENERATION: COMPLETED")

else:

    print("\nCONTROLLED BASELINE REGENERATION: NEEDS REVIEW")