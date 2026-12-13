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
import os
import gc
import time
import json
import random
import hashlib

import numpy as np
import pandas as pd
import torch
import transformers

import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path

from torch.utils.data import TensorDataset, DataLoader
from torch.distributions import Normal
from transformers import (
    BertTokenizerFast,
    BertModel,
    get_linear_schedule_with_warmup
)



ROOT = Path(str(_REPLICATION_ROOT))
RESULTS = ROOT / 'results'
CONFIGS = ROOT / 'configs'
PROCESSED = ROOT / 'data/processed'

MAIN = RESULTS / 'controlled_regeneration/caf0ffcdc4cf72d8'

backbone_config = json.loads(
    (CONFIGS / 'spert_backbone.json').read_text()
)

training_config = json.loads(
    (CONFIGS / 'spert_training.json').read_text()
)

assert torch.cuda.is_available(), "Enable GPU runtime."
assert 'L4' in torch.cuda.get_device_name(0), "Select L4 GPU."
assert torch.cuda.is_bf16_supported()

for name, current in [
    ('torch_version', str(torch.__version__)),
    ('transformers_version', transformers.__version__)
]:
    assert backbone_config[name] == current, (
        f"{name} mismatch: original={backbone_config[name]}, "
        f"current={current}"
    )

DEVICE = torch.device('cuda')
MODEL_NAME = backbone_config['backbone']
REVISION = backbone_config['revision']
MAX_LEN = backbone_config['max_length']

SEED = 42
SEEDS = [42, 43, 44]
HISTORY = [10, 200]

BATCH_SIZE = training_config['batch_size']
LEARNING_RATE = training_config['learning_rate']
STAGE1_EPOCHS = training_config['stage1_epochs']
PPO_EPOCHS = training_config['ppo_epochs']
PPO_LR = training_config['ppo_learning_rate']

USE_BF16 = True
PPO_BATCH = 256
PPO_UPDATES = 3
ACTION_STD = 0.22
PPO_CLIP = 0.20
VALUE_COEF = 0.20
LOG_CAP = float(np.log1p(1e7))

assert (STAGE1_EPOCHS, PPO_EPOCHS, BATCH_SIZE) == (
    3, 8, 16
)

print("=== SPERT SEED SENSITIVITY ===")
print("GPU:", torch.cuda.get_device_name(0))
print("Torch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("BF16: ENABLED")

# ==========================================
# 1. RESTORE ORIGINAL TRAINING FUNCTIONS
# ==========================================

source_path = (
    ROOT / 'src/recovery/original_spert_cells.txt'
)

source = source_path.read_text(encoding='utf-8')

parts = re.split(
    r'(?m)^={70}\n'
    r'ORIGINAL NOTEBOOK CELL INDEX: (\d+)\n'
    r'={70}\n',
    source
)

cells = {
    int(parts[i]): parts[i + 1].strip()
    for i in range(1, len(parts), 2)
}

required = {
    36: ['set_seed', 'SPERTStage1'],
    37: ['training_weights', 'train_stage1'],
    38: [
        'SPERTPPOHead', 'extract_states',
        'train_ppo', 'predict_ppo'
    ],
    39: ['run_spert_job']
}

for index, names in required.items():

    nodes = [
        node for node in ast.parse(cells[index]).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        and node.name in names
    ]

    assert {node.name for node in nodes} == set(names)

    module = ast.Module(body=nodes, type_ignores=[])

    exec(
        compile(
            ast.fix_missing_locations(module),
            f'original_spert_cell_{index}',
            'exec'
        ),
        globals()
    )

print("Original SPERT functions: RESTORED")

# ==========================================
# 2. FROZEN DATA AND PROJECT SELECTION
# ==========================================

DATASETS = {
    'TAWOS': {
        'data': 'tawos_primary_candidate.csv',
        'manifest': 'split_manifest.csv',
        'predictions': 'candidate_main_predictions.csv',
        'old_jobs': RESULTS / 'spert_jobs'
    },
    'NEO': {
        'data': 'neo_final_dataset.csv',
        'manifest': 'neo_split_manifest.csv',
        'predictions': 'neo_candidate_main_predictions.csv',
        'old_jobs': RESULTS / 'neo_spert_jobs'
    }
}

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def job_digest(
    train, test, pid, n, regime,
    budget, seed, phase
):

    settings = {
        'pipeline_version': 'v1',
        'project_id': int(pid),
        'history_size': int(n),
        'regime': regime,
        'source_budget': budget,
        'stage1_epochs': STAGE1_EPOCHS,
        'ppo_epochs': PPO_EPOCHS,
        'seed': seed,
        'phase': phase,
        'revision': REVISION,
        'train_ids': train['issue_id'].tolist(),
        'evaluation_ids': test['issue_id'].tolist()
    }

    return hashlib.sha256(
        json.dumps(settings, sort_keys=True).encode()
    ).hexdigest()[:16]


prepared = {}
plan = []

print("\n=== PROJECT AND TRAINING ORDER AUDIT ===")

for dataset, cfg in DATASETS.items():

    # CORRECTED:
    # Both historical SPERT implementations used integer IDs.
    # Preserve these IDs for checkpoint fingerprint generation.

    dtype = {'issue_id': 'int64'}

    data = pd.read_csv(
        PROCESSED / cfg['data'],
        dtype=dtype
    )

    manifest = pd.read_csv(
        CONFIGS / cfg['manifest'],
        dtype=dtype
    )

    data['effective_estimation_date'] = pd.to_datetime(
        data['effective_estimation_date'],
        format='mixed',
        utc=True
    )

    assert data['issue_id'].is_unique

    indexed = data.set_index('issue_id', drop=False)

    counts = (
        manifest.loc[manifest['role'].eq('local')]
        .groupby('target_project').size()
        .sort_index().sort_values(kind='stable')
    )

    projects = [
        int(counts.index[0]),
        int(counts.index[-1])
    ]

    assert len(set(projects)) == 2

    # String IDs are retained for saved prediction comparisons.

    original = pd.read_csv(
        MAIN / cfg['predictions'],
        dtype={'issue_id': str}
    )

    original = original.loc[
        original['model'].str.startswith('SPERT')
    ]

    def get_role(pid, role):

        ids = manifest.loc[
            manifest['target_project'].eq(pid) &
            manifest['role'].eq(role)
        ].sort_values('order')['issue_id']

        return indexed.loc[ids].copy()

    jobs = []

    for pid in projects:

        local = get_role(pid, 'local')
        source_fixed = get_role(pid, 'source_fixed')
        test = get_role(pid, 'test')

        assert len(source_fixed) == 2000

        cutoff = test['effective_estimation_date'].min()

        for n in HISTORY:

            history = local.head(n).copy()

            for regime in ['LO', 'MIX-BAL']:

                budget = (
                    'none' if regime == 'LO'
                    else 'fixed'
                )

                if regime == 'LO':

                    candidates = {
                        'local_only': history
                    }

                else:

                    candidates = {
                        'source_then_target': pd.concat([
                            source_fixed, history
                        ]),
                        'target_then_source': pd.concat([
                            history, source_fixed
                        ])
                    }

                # Determine original training order
                # from seed-42 checkpoint identity.

                pattern = (
                    f'p{pid}_n{n}_{regime}_'
                    f'{budget}_42_*.csv'
                )

                paths = list(
                    cfg['old_jobs'].rglob(pattern)
                )

                reference = original.loc[
                    original['project_id'].eq(pid) &
                    original['history_size'].eq(n) &
                    original['regime'].eq(regime) &
                    original['source_budget'].eq(budget)
                ]

                assert len(reference) == 2 * len(test)

                matches = []

                for order, train in candidates.items():

                    for path in paths:

                        digest = job_digest(
                            train, test, pid, n,
                            regime, budget, 42,
                            path.parent.name
                        )

                        if not path.stem.endswith(
                            '_' + digest
                        ):
                            continue

                        old = pd.read_csv(
                            path,
                            dtype={'issue_id': str}
                        )

                        paired = old.merge(
                            reference,
                            on=['model', 'issue_id'],
                            suffixes=('_job', '_main'),
                            validate='one_to_one'
                        )

                        if (
                            len(paired) == len(reference)
                            and np.allclose(
                                paired['predicted_job'],
                                paired['predicted_main'],
                                atol=1e-6,
                                rtol=1e-6
                            )
                        ):

                            matches.append(
                                (order, train, path)
                            )

                assert matches, (
                    f"Historical checkpoint identity not recovered: "
                    f"{dataset}, {pid}, {n}, {regime}"
                )

                assert len({
                    m[0] for m in matches
                }) == 1

                order, train, path = matches[0]

                assert train['issue_id'].is_unique

                assert train[
                    'effective_estimation_date'
                ].lt(cutoff).all()

                assert not (
                    set(train['issue_id']) &
                    set(test['issue_id'])
                )

                assert not (
                    set(train['text_hash']) &
                    set(test['text_hash'])
                )

                jobs.append((
                    pid, n, regime, budget, train, test
                ))

                plan.append({
                    'dataset': dataset,
                    'project_id': pid,
                    'available_local_history':
                        int(counts.loc[pid]),
                    'history_size': n,
                    'regime': regime,
                    'source_budget': budget,
                    'training_order': order,
                    'training_size': len(train),
                    'test_size': len(test),
                    'historical_checkpoint': str(path)
                })

        print(
            dataset, pid,
            "| Local history:", counts.loc[pid],
            "| Historical order: VERIFIED"
        )

    prepared[dataset] = (data, original, jobs)

plan = pd.DataFrame(plan)

assert len(plan) == 16

# ==========================================
# 3. FREEZE THE SENSITIVITY PROTOCOL
# ==========================================

protocol = {
    'pipeline': 'spert_seed_sensitivity_v1',
    'selection': 'minimum_and_maximum_local_history',
    'seeds': SEEDS,
    'history_sizes': HISTORY,
    'regimes': ['LO', 'MIX-BAL'],
    'fixed_source_budget': 2000,
    'backbone': backbone_config,
    'training': training_config,
    'source_sha256': sha256(source_path),
    'gpu': torch.cuda.get_device_name(0),
    'numpy': np.__version__,
    'pandas': pd.__version__,
    'bf16': True,
    'inputs': {
        name: {
            'data_sha256':
                sha256(PROCESSED / cfg['data']),
            'manifest_sha256':
                sha256(CONFIGS / cfg['manifest'])
        }
        for name, cfg in DATASETS.items()
    }
}

run_id = hashlib.sha256(
    json.dumps(
        protocol,
        sort_keys=True
    ).encode()
).hexdigest()[:16]

OUTPUT = (
    MAIN / 'spert_seed_sensitivity' / run_id
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)

(OUTPUT / 'protocol.json').write_text(
    json.dumps(protocol, indent=2)
)

plan.to_csv(
    OUTPUT / 'experiment_plan.csv',
    index=False
)

print("\n=== FROZEN EXPERIMENT PLAN ===\n")

print(
    plan.drop(
        columns='historical_checkpoint'
    ).to_string(index=False)
)

print("\nRun identity:", run_id)
print("Planned training jobs:", len(plan) * len(SEEDS))

# ==========================================
# 4. RUN ALL THREE SEEDS
# ==========================================

tokenizer = BertTokenizerFast.from_pretrained(
    MODEL_NAME,
    revision=REVISION
)

prediction_parts = []
completed = 0

for dataset, (data, original, jobs) in prepared.items():

    SPERT_RUN = OUTPUT / dataset / 'checkpoints'

    SPERT_RUN.mkdir(
        parents=True,
        exist_ok=True
    )

    phase = 'seed_sensitivity'

    tokens = tokenizer(
        data['title'].fillna('').tolist(),
        data['description'].fillna('').tolist(),
        truncation=True,
        padding='max_length',
        max_length=MAX_LEN,
        return_tensors='pt'
    )

    token_index = pd.Series(
        np.arange(len(data)),
        index=data['issue_id']
    )

    for pid, n, regime, budget, train, test in jobs:

        for seed in SEEDS:

            digest = job_digest(
                train, test, pid, n,
                regime, budget, seed, phase
            )

            path = SPERT_RUN / phase / (
                f'p{pid}_n{n}_{regime}_'
                f'{budget}_{seed}_{digest}.csv'
            )

            if path.exists():

                block = pd.read_csv(
                    path,
                    dtype={'issue_id': str}
                )

                status = 'RESTORED'

            else:

                block = run_spert_job(
                    train,
                    test,
                    pid,
                    n,
                    regime,
                    budget,
                    stage1_epochs=STAGE1_EPOCHS,
                    ppo_epochs=PPO_EPOCHS,
                    seed=seed,
                    phase=phase
                )

                status = 'COMPLETED'

            block['issue_id'] = (
                block['issue_id'].astype(str)
            )

            assert len(block) == 2 * len(test)

            assert not block.duplicated([
                'model', 'issue_id'
            ]).any()

            assert block['seed'].eq(seed).all()

            assert block['training_size'].eq(
                len(train)
            ).all()

            expected = pd.Series(
                test['storypoint'].to_numpy(float),
                index=test['issue_id'].astype(str)
            )

            for _, group in block.groupby('model'):

                assert set(group['issue_id']) == set(
                    expected.index
                )

                assert np.allclose(
                    group['actual'],
                    expected.loc[group['issue_id']]
                )

            assert np.isfinite(
                block['predicted']
            ).all()

            assert block['predicted'].ge(0).all()

            block['dataset'] = dataset

            prediction_parts.append(block)

            completed += 1

            print(
                dataset, pid, n, regime,
                f"| Seed {seed} | {status}",
                f"| {completed}/48",
                flush=True
            )

assert completed == 48

# ==========================================
# 5. COMPUTE SEED-SPECIFIC TRANSFER GAINS
# ==========================================

predictions = pd.concat(
    prediction_parts,
    ignore_index=True
)

KEYS = [
    'dataset', 'project_id', 'model',
    'history_size', 'regime',
    'source_budget', 'seed'
]

assert not predictions.duplicated(
    KEYS + ['issue_id']
).any()

predictions['absolute_error'] = np.abs(
    predictions['actual'] -
    predictions['predicted']
)

metrics = predictions.groupby(
    KEYS,
    as_index=False
).agg(
    mae=('absolute_error', 'mean'),
    mdae=('absolute_error', 'median'),
    test_size=('issue_id', 'size')
)

assert len(metrics) == 96

PAIR_KEYS = [
    'dataset', 'project_id', 'model',
    'history_size', 'seed'
]

lo = metrics.loc[
    metrics['regime'].eq('LO'),
    PAIR_KEYS + ['mae']
].rename(columns={
    'mae': 'lo_mae'
})

gains = metrics.loc[
    metrics['regime'].eq('MIX-BAL')
].merge(
    lo,
    on=PAIR_KEYS,
    validate='one_to_one'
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

assert len(gains) == 48

gains['descriptive_class'] = np.select(
    [
        gains['gain_pct'].isna(),
        gains['gain_pct'].gt(5),
        gains['gain_pct'].lt(-5)
    ],
    [
        'undefined',
        'positive',
        'negative'
    ],
    default='within_margin'
)

summary = gains.groupby(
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

summary['seed_range_pp'] = (
    summary['maximum_gain_pct'] -
    summary['minimum_gain_pct']
)

assert len(summary) == 16
assert summary['seeds'].eq(3).all()

# ==========================================
# 6. COMPARE FRESH SEED 42 WITH HISTORICAL 42
# ==========================================

original_parts = []

for dataset, (_, original, _) in prepared.items():

    original = original.copy()

    original['dataset'] = dataset

    original_parts.append(original)

historical = pd.concat(
    original_parts,
    ignore_index=True
)

MATCH_KEYS = [
    k for k in KEYS
    if k != 'seed'
] + ['issue_id']

replay42 = predictions.loc[
    predictions['seed'].eq(42)
]

paired42 = replay42.merge(
    historical[MATCH_KEYS + [
        'actual', 'predicted'
    ]],
    on=MATCH_KEYS,
    suffixes=('_fresh', '_historical'),
    validate='one_to_one'
)

assert len(paired42) == len(replay42)

assert np.allclose(
    paired42['actual_fresh'],
    paired42['actual_historical']
)

for version in ['fresh', 'historical']:

    paired42[f'error_{version}'] = np.abs(
        paired42[f'actual_{version}'] -
        paired42[f'predicted_{version}']
    )

paired42['prediction_difference'] = np.abs(
    paired42['predicted_fresh'] -
    paired42['predicted_historical']
)

seed42_audit = paired42.groupby(
    [k for k in KEYS if k != 'seed'],
    as_index=False
).agg(
    fresh_mae=('error_fresh', 'mean'),
    historical_mae=('error_historical', 'mean'),
    max_prediction_difference=(
        'prediction_difference', 'max'
    )
)

seed42_audit['absolute_mae_difference'] = np.abs(
    seed42_audit['fresh_mae'] -
    seed42_audit['historical_mae']
)

assert len(seed42_audit) == 32

# ==========================================
# 7. SAVE ALL SENSITIVITY RESULTS
# ==========================================

outputs = {
    'seed_predictions.csv': predictions,
    'seed_results.csv': metrics,
    'seed_transfer_gains.csv': gains,
    'seed_sensitivity_summary.csv': summary,
    'seed42_reproduction_audit.csv': seed42_audit
}

for filename, frame in outputs.items():

    path = OUTPUT / filename

    temp = path.with_suffix('.tmp')

    frame.to_csv(
        temp,
        index=False
    )

    temp.replace(path)

# ==========================================
# 8. FINAL REPORT
# ==========================================

print("\n=== TRANSFER GAINS ACROSS SEEDS ===\n")

print(gains.pivot_table(
    index=[
        'dataset', 'project_id',
        'model', 'history_size'
    ],
    columns='seed',
    values='gain_pct'
).round(4).to_string())

print("\n=== SEED VARIABILITY SUMMARY ===\n")

print(
    summary.round(4).to_string(index=False)
)

print("\n=== SEED-42 REPRODUCTION ===\n")

print(seed42_audit.groupby(
    ['dataset', 'model']
).agg(
    comparisons=('fresh_mae', 'size'),
    maximum_mae_difference=(
        'absolute_mae_difference', 'max'
    ),
    maximum_prediction_difference=(
        'max_prediction_difference', 'max'
    )
).to_string())

print("\n=== FINAL VALIDATION ===\n")

print("Training jobs:", completed)

print("Model evaluations:", len(metrics))

print("Transfer comparisons:", len(gains))

print("Seed sensitivity conditions:", len(summary))

print(
    "Historical seed-42 comparisons:",
    len(seed42_audit)
)

print(
    "Conditions changing descriptive class across seeds:",
    summary['distinct_transfer_classes'].gt(1).sum()
)

print(
    "Undefined relative gains:",
    gains['gain_pct'].isna().sum()
)

print("Original results overwritten: NO")
print("Output directory:", OUTPUT)

print("\nSPERT SEED SENSITIVITY: COMPLETED")