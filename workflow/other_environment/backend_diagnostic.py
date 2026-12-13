
import ast
import re
import json
import hashlib
import warnings
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.svm import LinearSVR
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, median_absolute_error
from threadpoolctl import threadpool_limits, threadpool_info

ROOT = Path('/content/drive/MyDrive/ColdStartSPE')
MAIN = ROOT / 'results/controlled_regeneration/caf0ffcdc4cf72d8'

OUT = ROOT / 'results/reviewer_extension_v1/07_cross_environment'

tag = sys.argv[1]

env = json.loads(
    (MAIN / 'environment.json').read_text()
)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

for name, version in [
    ('numpy', np.__version__),
    ('pandas', pd.__version__),
    ('scipy', scipy.__version__),
    ('sklearn', sklearn.__version__)
]:
    assert env[name] == version, name

source = ROOT / 'src/recovery/original_baseline_cells.txt'

assert sha256(source) == env['original_source_sha256']

parts = re.split(
    r'(?m)^={70}\n'
    r'ORIGINAL NOTEBOOK CELL INDEX: (\d+)\n'
    r'EXECUTION COUNT: [^\n]*\n'
    r'={70}\n',
    source.read_text()
)

cells = {
    int(parts[i]): parts[i + 1].strip()
    for i in range(1, len(parts), 2)
}

namespace = {
    'np': np,
    'pd': pd,
    'warnings': warnings,
    'TfidfVectorizer': TfidfVectorizer,
    'Ridge': Ridge,
    'LinearSVR': LinearSVR,
    'ConvergenceWarning': ConvergenceWarning,
    'mean_absolute_error': mean_absolute_error,
    'median_absolute_error': median_absolute_error,
    'SEED': 42
}

nodes = [
    node for node in ast.parse(cells[23]).body
    if isinstance(node, ast.FunctionDef)
    and node.name in ['weighted_median', 'evaluate']
]

assert {x.name for x in nodes} == {
    'weighted_median', 'evaluate'
}

exec(
    compile(
        ast.fix_missing_locations(
            ast.Module(body=nodes, type_ignores=[])
        ),
        'original_cell_23',
        'exec'
    ),
    namespace
)

data_path = ROOT / 'data/processed/tawos_primary_candidate.csv'
manifest_path = ROOT / 'configs/split_manifest.csv'

assert sha256(data_path) == env['input_files']['TAWOS']['data']
assert sha256(manifest_path) == env['input_files']['TAWOS']['manifest']

data = pd.read_csv(data_path)

data['text'] = (
    data['title'].fillna('') + ' ' +
    data['description'].fillna('')
)

data = data.set_index('issue_id', drop=False)

manifest = pd.read_csv(manifest_path)
cases = pd.read_csv(OUT / 'diagnostic_cases.csv')

def get_role(pid, role):
    ids = manifest.loc[
        manifest['target_project'].eq(pid)
        & manifest['role'].eq(role)
    ].sort_values('order')['issue_id']
    return data.loc[ids].copy()

predictions = []

with threadpool_limits(limits=1):

    backends = threadpool_info()

    print('Backend:', tag)

    for lib in backends:
        if lib['internal_api'] == 'openblas':
            print(
                lib['version'],
                lib.get('architecture')
            )

    for row in cases.itertuples(index=False):

        pid = int(row.project_id)
        n = int(row.history_size)
        regime = row.regime
        budget = row.source_budget

        local = get_role(pid, 'local').head(n)
        test = get_role(pid, 'test')

        if regime == 'LO':
            train = local
        elif regime == 'SO':
            train = get_role(pid, 'source_' + budget)
        else:
            train = pd.concat([
                get_role(pid, 'source_' + budget),
                local
            ])

        assert train['issue_id'].is_unique

        assert not (
            set(train['issue_id']) & set(test['issue_id'])
        )

        namespace['results'] = []
        namespace['predictions'] = []

        namespace['evaluate'](
            train, test, pid, n, regime, budget
        )

        block = pd.DataFrame(
            namespace['predictions']
        )

        block = block.loc[
            block['model'].eq('TFIDF_Ridge')
        ].copy()

        assert len(block) == len(test)

        block['dataset'] = 'TAWOS'
        predictions.append(block)

        print('Completed:', pid, n, regime, budget)

pd.concat(predictions, ignore_index=True).to_csv(
    OUT / f'diagnostic_{tag}.csv', index=False
)

(OUT / f'diagnostic_{tag}_environment.json').write_text(
    json.dumps({
        'python': platform.python_version(),
        'threadpools': backends
    }, indent=2)
)
