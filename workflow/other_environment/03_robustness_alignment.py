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

from threadpoolctl import threadpool_limits, threadpool_info

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.svm import LinearSVR
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, median_absolute_error



ROOT = Path(str(_REPLICATION_ROOT))
RESULTS = ROOT / 'results'
PROCESSED = ROOT / 'data/processed'
CONFIGS = ROOT / 'configs'
AUDITS = ROOT / 'audits'

RUN_ID = 'd972ea3873dd5c2a'
OUTPUT = RESULTS / 'controlled_regeneration' / RUN_ID

HISTORY = [10, 25, 50, 100, 200]

MODELS = [
    'Median',
    'TFIDF_Ridge',
    'TFIDF_SVR',
    'Embedding_Ridge'
]

KEYS = [
    'dataset', 'project_id', 'model',
    'history_size', 'regime', 'source_budget'
]

PRED_KEYS = KEYS + ['issue_id']

# ==========================================
# 1. VERIFY CONTROLLED ENVIRONMENT
# ==========================================

environment = json.loads(
    (OUTPUT / 'environment.json').read_text()
)

versions = {
    'python': platform.python_version(),
    'numpy': np.__version__,
    'pandas': pd.__version__,
    'scipy': scipy.__version__,
    'sklearn': sklearn.__version__
}

for name, version in versions.items():
    assert version == environment[name], (
        f"Environment mismatch: {name}: "
        f"{version} versus {environment[name]}"
    )

def sha256(path):
    digest = hashlib.sha256()

    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            digest.update(block)

    return digest.hexdigest()

source_path = (
    ROOT / 'src/recovery/original_baseline_cells.txt'
)

assert sha256(source_path) == (
    environment['original_source_sha256']
)

print("=== CONTROLLED ROBUSTNESS ALIGNMENT ===")
print("Main regeneration:", RUN_ID)
print("Package versions: VERIFIED")

# ==========================================
# 2. RESTORE ORIGINAL FUNCTIONS
# ==========================================

parts = re.split(
    r'(?m)^={70}\n'
    r'ORIGINAL NOTEBOOK CELL INDEX: (\d+)\n'
    r'EXECUTION COUNT: [^\n]*\n'
    r'={70}\n',
    source_path.read_text()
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

    functions = [
        node for node in ast.parse(cells[index]).body
        if isinstance(node, ast.FunctionDef)
        and node.name in names
    ]

    assert {f.name for f in functions} == set(names)

    module = ast.Module(
        body=functions, type_ignores=[]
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
    23, ['weighted_median', 'evaluate'], tawos_ns
)

restore(
    25, ['evaluate_svr'], tawos_ns
)

restore(
    29, ['evaluate_embedding'], tawos_ns
)

restore(
    73,
    ['training_weights', 'weighted_median', 'fit_predict'],
    neo_ns
)

restore(
    74, ['training_weights'], neo_emb_ns
)

print("Original training functions: RESTORED")

# ==========================================
# 3. LOAD PROSPECTIVE CONFIGURATION
# ==========================================

rolling_path = (
    CONFIGS / 'rolling_origin_candidate_manifest.csv'
)

rolling_audit_path = (
    AUDITS / 'rolling_origin_feasibility.csv'
)

rolling = pd.read_csv(
    rolling_path,
    dtype={'issue_id': str}
)

rolling_audit = pd.read_csv(rolling_audit_path)

rolling_audit['origin'] = pd.to_datetime(
    rolling_audit['origin'],
    format='mixed',
    utc=True
)

assert len(rolling_audit) == 90
assert rolling_audit['eligible_all'].sum() == 90
assert rolling_audit['eligible_fixed'].sum() == 42

with threadpool_limits(limits=1):
    numerical_environment = threadpool_info()

alignment_config = {
    'pipeline_version': 'robustness_alignment_v1',
    'main_run': RUN_ID,
    'versions': versions,
    'numerical_threads': 1,
    'threadpools': numerical_environment,
    'source_sha256': sha256(source_path),
    'rolling_manifest_sha256': sha256(rolling_path),
    'rolling_audit_sha256': sha256(rolling_audit_path),
    'mixed_training_order': {
        'TAWOS': 'source_then_target',
        'NEO': 'target_then_source'
    },
    'original_results_overwritten': False
}

alignment_id = hashlib.sha256(
    json.dumps(
        alignment_config, sort_keys=True
    ).encode()
).hexdigest()[:16]

ALIGN = OUTPUT / 'robustness_alignment' / alignment_id
CHECKPOINTS = ALIGN / 'checkpoints'

CHECKPOINTS.mkdir(parents=True, exist_ok=True)

(ALIGN / 'environment.json').write_text(
    json.dumps(alignment_config, indent=2)
)

print("Alignment ID:", alignment_id)

# ==========================================
# 4. ORIGINAL MODEL EXECUTION
# ==========================================

def run_job(dataset, train, test, pid, n,
            regime, budget, embeddings):

    if dataset == 'TAWOS':

        for name in [
            'results', 'predictions',
            'svr_results', 'svr_predictions',
            'embedding_results', 'embedding_predictions'
        ]:
            tawos_ns[name] = []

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

        result['convergence_warning'] = (
            result['model'].eq('TFIDF_SVR') &
            (not tawos_ns['svr_results'][0]['converged'])
        )

    else:

        parts = []

        for model in [
            'Median', 'TFIDF_Ridge', 'TFIDF_SVR'
        ]:

            pred, warning = neo_ns['fit_predict'](
                train, test, pid, regime, model
            )

            parts.append(pd.DataFrame({
                'model': model,
                'issue_id': test['issue_id'].to_numpy(),
                'actual': test['storypoint'].to_numpy(float),
                'predicted': pred,
                'convergence_warning': warning
            }))

        estimator = Ridge(alpha=1.0, solver='lsqr')

        estimator.fit(
            embeddings[train['embedding_row'].to_numpy()],
            train['storypoint'].to_numpy(float),
            sample_weight=neo_emb_ns['training_weights'](
                train, pid, regime
            )
        )

        pred = np.maximum(
            estimator.predict(
                embeddings[test['embedding_row'].to_numpy()]
            ),
            0
        )

        parts.append(pd.DataFrame({
            'model': 'Embedding_Ridge',
            'issue_id': test['issue_id'].to_numpy(),
            'actual': test['storypoint'].to_numpy(float),
            'predicted': pred,
            'convergence_warning': False
        }))

        result = pd.concat(parts, ignore_index=True)

    result['dataset'] = dataset
    result['project_id'] = pid
    result['history_size'] = n
    result['regime'] = regime
    result['source_budget'] = budget

    result['training_size'] = len(train)
    result['test_size'] = len(test)

    result['issue_id'] = result['issue_id'].astype(str)
    result['predicted'] = result['predicted'].astype(float)

    result['absolute_error'] = np.abs(
        result['actual'] - result['predicted']
    )

    assert len(result) == 4 * len(test)
    assert np.isfinite(result['predicted']).all()
    assert result['predicted'].ge(0).all()

    return result


def atomic_save(frame, path):
    temp = path.with_suffix('.tmp')
    frame.to_csv(temp, index=False)
    temp.replace(path)


def validate_block(block, jobs, test, dataset, pid, n):

    assert block['dataset'].eq(dataset).all()
    assert block['project_id'].eq(pid).all()
    assert block['history_size'].eq(n).all()

    expected = {
        (model, regime, budget): len(train)
        for regime, budget, train in jobs
        for model in MODELS
    }

    cols = ['model', 'regime', 'source_budget']

    assert set(
        block[cols].itertuples(index=False, name=None)
    ) == set(expected)

    assert len(block) == len(expected) * len(test)
    assert not block.duplicated(PRED_KEYS).any()

    actual = pd.Series(
        test['storypoint'].to_numpy(float),
        index=test['issue_id'].astype(str)
    )

    for condition, group in block.groupby(cols):

        assert set(group['issue_id']) == set(actual.index)
        assert len(group) == len(test)

        assert group['training_size'].eq(
            expected[condition]
        ).all()

        assert np.allclose(
            group['actual'],
            actual.loc[group['issue_id']].to_numpy()
        )

    assert np.isfinite(block['predicted']).all()
    assert block['predicted'].ge(0).all()

# ==========================================
# 5. REGENERATE ROBUSTNESS EXPERIMENTS
# ==========================================

DATASETS = {
    'TAWOS': (
        'tawos_primary_candidate.csv',
        'split_manifest.csv',
        'sentence_embeddings.npz'
    ),
    'NEO': (
        'neo_final_dataset.csv',
        'neo_split_manifest.csv',
        'neo_sentence_embeddings.npz'
    )
}

all_parts = {'recent': [], 'rolling': []}
completed = 0
restored = 0

with threadpool_limits(limits=1):

    for dataset, (data_file, manifest_file, emb_file) in DATASETS.items():

        print("\nDATASET:", dataset)

        expected_hashes = environment['input_files'][dataset]

        for key, path in [
            ('data', PROCESSED / data_file),
            ('manifest', CONFIGS / manifest_file),
            ('embeddings', PROCESSED / emb_file)
        ]:
            assert sha256(path) == expected_hashes[key]

        dtype = (
            {'issue_id': str}
            if dataset == 'NEO'
            else None
        )

        data = pd.read_csv(
            PROCESSED / data_file,
            dtype=dtype,
            low_memory=False
        )

        manifest = pd.read_csv(
            CONFIGS / manifest_file,
            dtype={'issue_id': str}
        )

        separator = ' ' if dataset == 'TAWOS' else '\n'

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
            PROCESSED / emb_file,
            allow_pickle=False
        ) as cache:

            embeddings = cache['embeddings']
            embedding_ids = cache['issue_ids']

        assert embeddings.shape == (len(data), 384)
        assert np.isfinite(embeddings).all()

        if dataset == 'TAWOS':

            tawos_ns['embeddings'] = embeddings

            tawos_ns['embedding_index'] = pd.Series(
                np.arange(len(embeddings)),
                index=embedding_ids
            )

            assert set(embedding_ids) == set(data['issue_id'])

        else:

            assert np.array_equal(
                embedding_ids.astype(str),
                data['issue_id'].to_numpy(str)
            )

            data['embedding_row'] = np.arange(len(data))

        # Preserve native issue_id values inside the data,
        # while allowing consistent manifest lookup.

        data.index = data['issue_id'].astype(str)

        assert data.index.is_unique

        def get_role(m, role):

            ids = m.loc[
                m['role'].eq(role)
            ].sort_values('order')['issue_id']

            return data.loc[ids].copy()

        for design in ['recent', 'rolling']:

            for pid in sorted(manifest['target_project'].unique()):

                for n in HISTORY:

                    if design == 'recent':

                        m = manifest.loc[
                            manifest['target_project'].eq(pid)
                        ]

                        local = get_role(m, 'local')

                        if dataset == 'TAWOS':
                            local = local.reset_index(
                                drop=True
                            ).sort_values([
                                'effective_estimation_date',
                                'issue_id'
                            ])

                        local = local.tail(n).copy()
                        test = get_role(m, 'test')

                        sources = {
                            'fixed': get_role(m, 'source_fixed')
                        }

                        cutoff = test[
                            'effective_estimation_date'
                        ].min()

                    else:

                        m = rolling.loc[
                            rolling['dataset'].eq(dataset) &
                            rolling['target_project'].eq(pid) &
                            rolling['history_size'].eq(n)
                        ]

                        a = rolling_audit.loc[
                            rolling_audit['dataset'].eq(dataset) &
                            rolling_audit['project_id'].eq(pid) &
                            rolling_audit['history_size'].eq(n)
                        ]

                        assert len(a) == 1
                        a = a.iloc[0]

                        local = get_role(m, 'local')
                        test = get_role(m, 'test')

                        sources = {
                            'all': get_role(m, 'source_all')
                        }

                        if a['eligible_fixed']:
                            sources['fixed'] = get_role(
                                m, 'source_fixed'
                            )

                        cutoff = a['origin']

                    assert len(local) == n
                    assert len(test) >= 100
                    assert local['project_id'].eq(pid).all()
                    assert test['project_id'].eq(pid).all()

                    if design == 'recent':
                        assert local[
                            'effective_estimation_date'
                        ].lt(cutoff).all()
                    else:
                        assert local[
                            'effective_estimation_date'
                        ].le(cutoff).all()

                        assert test[
                            'effective_estimation_date'
                        ].gt(cutoff).all()

                    jobs = [('LO', 'none', local)]

                    for budget, source in sources.items():

                        assert source['project_id'].ne(pid).all()

                        assert source[
                            'effective_estimation_date'
                        ].lt(cutoff).all()

                        if budget == 'fixed':
                            assert len(source) == 2000

                        mixed = pd.concat(
                            [source, local]
                            if dataset == 'TAWOS'
                            else [local, source]
                        )

                        if design == 'rolling':
                            jobs.append(('SO', budget, source))

                        jobs.extend([
                            ('MIX', budget, mixed),
                            ('MIX-BAL', budget, mixed)
                        ])

                    for regime, budget, train in jobs:

                        assert train['issue_id'].is_unique

                        assert not (
                            set(train['issue_id']) &
                            set(test['issue_id'])
                        )

                        assert not (
                            set(train['text_hash']) &
                            set(test['text_hash'])
                        )

                    checkpoint = CHECKPOINTS / (
                        f'{dataset}_{design}_p{pid}_n{n}.csv'
                    )

                    if checkpoint.exists():

                        block = pd.read_csv(
                            checkpoint,
                            dtype={'issue_id': str},
                            float_precision='round_trip'
                        )

                        restored += len(jobs) * 4

                    else:

                        block = pd.concat([
                            run_job(
                                dataset, train, test,
                                pid, n, regime, budget,
                                embeddings
                            )
                            for regime, budget, train in jobs
                        ], ignore_index=True)

                    validate_block(
                        block, jobs, test, dataset, pid, n
                    )

                    atomic_save(block, checkpoint)

                    all_parts[design].append(block)

                    completed += len(jobs) * 4

                print(
                    f"{dataset} | {design} | Project {pid}"
                    f" | Progress: {completed}/3024",
                    flush=True
                )

assert completed == 3024

# ==========================================
# 6. COMPARE WITH ORIGINAL ROBUSTNESS RESULTS
# ==========================================

comparison_parts = []
gain_parts = []

for design in ['recent', 'rolling']:

    pred = pd.concat(
        all_parts[design], ignore_index=True
    )

    pred['absolute_error'] = np.abs(
        pred['actual'] - pred['predicted']
    )

    expected_predictions = (
        203640 if design == 'recent' else 194448
    )

    expected_evaluations = (
        1080 if design == 'recent' else 1944
    )

    assert len(pred) == expected_predictions
    assert not pred.duplicated(PRED_KEYS).any()

    metrics = pred.groupby(
        KEYS, as_index=False
    ).agg(
        training_size=('training_size', 'first'),
        test_size=('issue_id', 'size'),
        mae=('absolute_error', 'mean'),
        mdae=('absolute_error', 'median'),
        convergence_warning=('convergence_warning', 'max')
    )

    assert len(metrics) == expected_evaluations

    if design == 'recent':

        original_parts = []

        for dataset, filename in [
            ('TAWOS', 'recent_history_predictions.csv'),
            ('NEO', 'neo_recent_history_predictions.csv')
        ]:

            old = pd.read_csv(
                RESULTS / filename,
                dtype={'issue_id': str},
                usecols=[
                    k for k in PRED_KEYS if k != 'dataset'
                ] + ['actual', 'predicted']
            )

            old['dataset'] = dataset
            original_parts.append(old)

        original = pd.concat(
            original_parts, ignore_index=True
        )

    else:

        original = pd.read_csv(
            RESULTS / 'rolling_origin_predictions.csv',
            dtype={'issue_id': str},
            usecols=PRED_KEYS + ['actual', 'predicted']
        )

    paired = original.merge(
        pred[PRED_KEYS + ['actual', 'predicted']],
        on=PRED_KEYS,
        suffixes=('_original', '_aligned'),
        validate='one_to_one'
    )

    assert len(paired) == len(pred) == len(original)

    assert np.allclose(
        paired['actual_original'],
        paired['actual_aligned']
    )

    for version in ['original', 'aligned']:

        paired[f'error_{version}'] = np.abs(
            paired[f'actual_{version}'] -
            paired[f'predicted_{version}']
        )

    paired['prediction_difference'] = np.abs(
        paired['predicted_original'] -
        paired['predicted_aligned']
    )

    comparison = paired.groupby(
        KEYS, as_index=False
    ).agg(
        original_mae=('error_original', 'mean'),
        aligned_mae=('error_aligned', 'mean'),
        max_prediction_difference=(
            'prediction_difference', 'max'
        )
    )

    comparison['absolute_mae_difference'] = np.abs(
        comparison['aligned_mae'] -
        comparison['original_mae']
    )

    comparison['design'] = design
    comparison_parts.append(comparison)

    # Regenerate transfer gains.

    pair_keys = [
        'dataset', 'project_id',
        'model', 'history_size'
    ]

    lo = metrics.loc[
        metrics['regime'].eq('LO'),
        pair_keys + ['mae']
    ].rename(columns={'mae': 'lo_mae'})

    gains = metrics.loc[
        metrics['regime'].isin(['MIX', 'MIX-BAL'])
    ].merge(
        lo, on=pair_keys,
        validate='many_to_one'
    )

    gains['absolute_gain'] = gains['lo_mae'] - gains['mae']

    gains['gain_pct'] = np.divide(
        100 * gains['absolute_gain'],
        gains['lo_mae'],
        out=np.full(len(gains), np.nan),
        where=gains['lo_mae'].to_numpy() > 0
    )

    assert len(gains) == (
        720 if design == 'recent' else 1056
    )

    atomic_save(
        pred, ALIGN / f'{design}_predictions.csv'
    )

    atomic_save(
        metrics, ALIGN / f'{design}_results.csv'
    )

    atomic_save(
        gains, ALIGN / f'{design}_transfer_gains.csv'
    )

    gains['design'] = design
    gain_parts.append(gains)

    print(
        f"\n{design}: {len(metrics)} evaluations,"
        f" {len(pred)} predictions,"
        f" {metrics['convergence_warning'].sum()} warnings"
    )

# ==========================================
# 7. FINAL ALIGNMENT REPORT
# ==========================================

comparison = pd.concat(
    comparison_parts, ignore_index=True
)

gains = pd.concat(
    gain_parts, ignore_index=True
)

assert len(comparison) == 3024
assert len(gains) == 1776

comparison['above_010'] = (
    comparison['absolute_mae_difference'].gt(0.10)
)

summary = comparison.groupby(
    ['dataset', 'design', 'model'],
    as_index=False
).agg(
    evaluations=('original_mae', 'size'),
    median_mae_difference=('absolute_mae_difference', 'median'),
    maximum_mae_difference=('absolute_mae_difference', 'max'),
    maximum_prediction_difference=('max_prediction_difference', 'max'),
    differences_above_010=('above_010', 'sum')
)

atomic_save(
    comparison,
    ALIGN / 'original_aligned_comparison.csv'
)

atomic_save(
    summary,
    ALIGN / 'alignment_difference_summary.csv'
)

print("\n=== ALIGNMENT DIFFERENCES ===\n")

print(summary.round(8).to_string(index=False))

print("\n=== FINAL VALIDATION ===\n")

print("Aligned evaluations:", len(comparison))
print("New evaluations:", completed - restored)
print("Restored evaluations:", restored)
print("Aligned predictions:", 398088)
print("Paired mixed transfer comparisons:", len(gains))
print("MAE differences exceeding 0.10:",
      comparison['above_010'].sum())

print("Undefined relative gains:",
      gains['gain_pct'].isna().sum())

print("Package version checks: PASSED")
print("Input file identity checks: PASSED")
print("Temporal leakage checks: PASSED")
print("Exact duplicate leakage checks: PASSED")
print("Original results overwritten: NO")
print("Output directory:", ALIGN)

print("\nCONTROLLED ROBUSTNESS ALIGNMENT: COMPLETED")