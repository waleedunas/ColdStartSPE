"""ColdStartSPE: post-analysis three-seed extension. Run plan once, then workers 0..2.
Original inputs are read-only. Only the extension directory is written.
"""
import argparse
import ast
import gc
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/ColdStartSPE')
MAIN = ROOT / 'results/controlled_regeneration/caf0ffcdc4cf72d8'
EXT = ROOT / 'results/reviewer_extension_v1'
OUT = EXT / '06_neural_extension'
FROZEN = ROOT / 'results/frozen_publication'
CONFIGS = ROOT / 'configs'
PROCESSED = ROOT / 'data/processed'
OLD_SEEDS = MAIN / 'spert_seed_sensitivity/7b9805e7a198cfe5'
SOURCE = ROOT / 'src/recovery/original_spert_cells.txt'
HISTORY = [10, 25, 50, 100, 200]
MODELS = ['SPERT_Stage1', 'SPERT_PPO']
KEY = ['dataset', 'project_id', 'history_size', 'regime', 'source_budget']
PKEY = KEY + ['seed', 'model', 'issue_id']
DATASETS = {
    'TAWOS': ('tawos_primary_candidate.csv', 'split_manifest.csv', 'candidate_main_predictions.csv', 'spert_jobs', 12),
    'NEO': ('neo_final_dataset.csv', 'neo_split_manifest.csv', 'neo_candidate_main_predictions.csv', 'neo_spert_jobs', 6),
}
ATOL = RTOL = 1e-6  # original historical neural comparison tolerance


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True))
    os.replace(tmp, path)


def atomic_csv(path, df):
    tmp = path.with_suffix('.tmp')
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def read_csv(path):
    return pd.read_csv(path, dtype={'issue_id': str}, float_precision='round_trip')


def checked_registry():
    freeze = json.loads((FROZEN / 'publication_freeze.json').read_text())
    path = FROZEN / 'canonical_artifact_registry.csv'
    assert sha256(path) == freeze['registry_sha256']
    assert freeze['freeze_version'] == 'float64_corrected_v2'
    assert freeze['main_run'] == MAIN.name and freeze['target_projects'] == 18
    registry = pd.read_csv(path)
    return dict(zip(registry.relative_path, registry.sha256))


def verify(path, registry):
    expected = registry[str(path.relative_to(ROOT))]
    assert sha256(path) == expected, f'Checksum mismatch: {path}'


def configs(registry):
    verify(OLD_SEEDS / 'protocol.json', registry)
    hist = json.loads((OLD_SEEDS / 'protocol.json').read_text())
    backbone = json.loads((CONFIGS / 'spert_backbone.json').read_text())
    training = json.loads((CONFIGS / 'spert_training.json').read_text())
    assert backbone == hist['backbone'] and training == hist['training']
    assert sha256(SOURCE) == hist['source_sha256']
    assert hist['seeds'] == [42, 43, 44] and hist['bf16'] is True
    return hist, backbone, training


def load_dataset(name, registry, hist):
    data_file, manifest_file, pred_file, _, count = DATASETS[name]
    dp, mp, pp = PROCESSED / data_file, CONFIGS / manifest_file, MAIN / pred_file
    assert sha256(dp) == hist['inputs'][name]['data_sha256']
    assert sha256(mp) == hist['inputs'][name]['manifest_sha256']
    verify(pp, registry)
    data = pd.read_csv(dp, dtype={'issue_id': 'int64'})
    manifest = pd.read_csv(mp, dtype={'issue_id': 'int64'})
    data['effective_estimation_date'] = pd.to_datetime(data['effective_estimation_date'], format='mixed', utc=True)
    assert data.issue_id.is_unique
    assert len(manifest.loc[manifest.role.eq('local'), 'target_project'].unique()) == count
    original = read_csv(pp)
    original = original[original.model.isin(MODELS)].copy()
    original['dataset'] = name
    original['seed'] = 42
    assert not original.duplicated(PKEY).any()
    assert len(original.groupby(KEY + ['model'])) == count * 27 * 2
    return data, manifest, original


def get_roles(data, manifest, pid):
    indexed = data.set_index('issue_id', drop=False)
    roles = {}
    for role in ['local', 'test', 'source_all', 'source_fixed']:
        selected = manifest[manifest.target_project.eq(pid) & manifest.role.eq(role)].sort_values('order')
        assert selected.issue_id.is_unique
        assert selected['order'].is_unique
        roles[role] = indexed.loc[selected.issue_id].copy()
    assert len(roles['local']) >= 200 and len(roles['test']) >= 100
    assert len(roles['source_fixed']) == 2000
    assert len(roles['source_all']) >= 2000
    return roles


def train_candidates(roles, n, regime, budget):
    if regime == 'SO':
        return {'source_only': roles['source_' + budget]}
    local = roles['local'].head(n).copy()
    if regime == 'LO':
        return {'local_only': local}
    source = roles['source_' + budget]
    return {'source_then_target': pd.concat([source, local]),
            'target_then_source': pd.concat([local, source])}


def audit_split(train, test):
    assert train.issue_id.is_unique and test.issue_id.is_unique
    assert train.effective_estimation_date.lt(test.effective_estimation_date.min()).all()
    assert not (set(train.issue_id) & set(test.issue_id))
    assert not (set(train.text_hash) & set(test.text_hash))


def ids_digest(train, test):
    return hashlib.sha256(json.dumps({'train': train.issue_id.tolist(), 'test': test.issue_id.tolist()}, sort_keys=True).encode()).hexdigest()


def historical_digest(train, test, pid, n, regime, budget, phase, backbone, training):
    settings = {'pipeline_version': 'v1', 'project_id': int(pid), 'history_size': int(n),
        'regime': regime, 'source_budget': budget, 'stage1_epochs': training['stage1_epochs'],
        'ppo_epochs': training['ppo_epochs'], 'seed': 42, 'phase': phase, 'revision': backbone['revision'],
        'train_ids': train.issue_id.tolist(), 'evaluation_ids': test.issue_id.tolist()}
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]


def validate_block(block, job, test, expected_seed, train_size):
    block = block.copy()
    block['issue_id'] = block.issue_id.astype(str)
    for k in ['project_id', 'history_size', 'regime', 'source_budget']:
        assert block[k].eq(job[k]).all(), (k, job)
    if 'seed' in block:
        assert block.seed.eq(expected_seed).all()
    if 'training_size' in block:
        assert block.training_size.eq(train_size).all()
    assert len(block) == 2 * len(test)
    assert set(block.model) == set(MODELS)
    assert not block.duplicated(['model', 'issue_id']).any()
    actual = pd.Series(test.storypoint.to_numpy(float), index=test.issue_id.astype(str))
    for _, g in block.groupby('model'):
        assert set(g.issue_id) == set(actual.index)
        np.testing.assert_allclose(g.actual, actual.loc[g.issue_id], atol=1e-8, rtol=1e-8)
    assert np.isfinite(block[['actual', 'predicted']]).all().all()
    assert block.predicted.ge(0).all()
    return block


def compare(a, b):
    z = a.merge(b, on=['model', 'issue_id'], suffixes=('_a', '_b'), validate='one_to_one')
    assert len(z) == len(a) == len(b)
    np.testing.assert_allclose(z.actual_a, z.actual_b, atol=1e-8, rtol=1e-8)
    delta = float(np.abs(z.predicted_a - z.predicted_b).max())
    return delta, bool(np.allclose(z.predicted_a, z.predicted_b, atol=ATOL, rtol=RTOL))


def job_key(row):
    return (str(row['dataset']), int(row['project_id']), int(row['history_size']), str(row['regime']), str(row['source_budget']))


def job_id(row, seed):
    return '_'.join(map(str, job_key(row))) + '_' + str(seed)


def estimate_seconds(n):
    # Illustrative scheduling cost using the observed L4 benchmark.
    return max(3.0, float(np.interp(n, [200, 2200, 8991], [6.1728, 38.3213, 154.6345]))) if n <= 8991 else 154.6345 + (n-8991)*0.01713


def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'plan.json').exists(), 'Plan already exists. Use existing plan; do not overwrite.'
    assert json.loads((EXT / 'progress.json').read_text())['05']['status'] == 'passed'
    registry = checked_registry()
    hist, backbone, training = configs(registry)
    verify(OLD_SEEDS / 'seed_predictions.csv', registry)
    verify(OLD_SEEDS / 'experiment_plan.csv', registry)
    existing = read_csv(OLD_SEEDS / 'seed_predictions.csv')
    old_plan = pd.read_csv(OLD_SEEDS / 'experiment_plan.csv')
    assert len(old_plan) == 16 and len(existing) == 26712
    assert not existing.duplicated(PKEY).any() and set(existing.seed) == {42,43,44}
    reused_keys = {job_key(r): r for r in old_plan.to_dict('records')}
    assert len(reused_keys) == 16
    configs_out, jobs_out = [], []
    found_reuse = set()
    for name, (_, _, _, old_dir, count) in DATASETS.items():
        data, manifest, canonical = load_dataset(name, registry, hist)
        # List historical prediction checkpoints once, not once per job.
        index = {}
        for p in (ROOT / 'results' / old_dir).rglob('p*_42_*.csv'):
            index.setdefault(p.stem.rsplit('_',1)[0], []).append(p)
        print(name, 'historical files indexed:', sum(map(len,index.values())), flush=True)
        canonical_groups = {k: g for k,g in canonical.groupby(KEY, sort=False)}
        old_groups = {k: g for k,g in existing[existing.dataset.eq(name)].groupby(KEY+['seed'], sort=False)}
        for pid in sorted(manifest.loc[manifest.role.eq('local'),'target_project'].unique()):
            pid = int(pid)
            roles = get_roles(data, manifest, pid)
            test = roles['test']
            conditions = [(0,'SO',b) for b in ['all','fixed']]
            for n in HISTORY:
                conditions += [(n,'LO','none')] + [(n,r,b) for b in ['all','fixed'] for r in ['MIX','MIX-BAL']]
            assert len(conditions) == 27
            for n, regime, budget in conditions:
                row = dict(dataset=name, project_id=pid, history_size=n, regime=regime, source_budget=budget)
                key = job_key(row)
                ref = canonical_groups[key]
                candidates = train_candidates(roles,n,regime,budget)
                matches = []
                for order, train in candidates.items():
                    audit_split(train,test)
                    for p in index.get(f'p{pid}_n{n}_{regime}_{budget}_42', []):
                        digest = historical_digest(train,test,pid,n,regime,budget,p.parent.name,backbone,training)
                        if not p.stem.endswith('_'+digest):
                            continue
                        old = validate_block(read_csv(p),row,test,42,len(train))
                        delta, passed = compare(old,ref)
                        if passed:
                            matches.append((order,train,p,delta))
                assert matches, f'Historical identity not recovered: {key}'
                assert len({m[0] for m in matches}) == 1, f'Ambiguous training order: {key}'
                order,train,p,delta = matches[0]
                validate_block(ref,row,test,42,len(train))
                row.update(training_order=order, training_size=len(train), test_size=len(test), ids_sha256=ids_digest(train,test), historical_checkpoint=str(p.relative_to(ROOT)), historical_max_difference=delta, estimated_seconds=estimate_seconds(len(train)))
                reuse = key in reused_keys
                if reuse:
                    prior = reused_keys[key]
                    assert prior['training_order'] == order and int(prior['training_size']) == len(train) and int(prior['test_size']) == len(test)
                    for seed in [42,43,44]:
                        old = validate_block(old_groups[key+(seed,)],row,test,seed,len(train))
                        if seed == 42:
                            assert compare(old,ref)[1], f'Prior seed-42 mismatch: {key}'
                    found_reuse.add(key)
                row['reuse_seeds_43_44'] = reuse
                configs_out.append(row)
                if not reuse:
                    for seed in [43,44]:
                        jobs_out.append({**row,'seed':seed,'job_id':job_id(row,seed)})
            print(name, pid, '27 historical configurations verified', flush=True)
    assert len(configs_out) == 486 and len(found_reuse) == 16 and len(jobs_out) == 940
    assert len({j['job_id'] for j in jobs_out}) == 940
    # Fixed disjoint shards, approximately balanced by measured cost.
    loads = [0.0]*3
    for j in sorted(jobs_out,key=lambda j:(-j['estimated_seconds'],j['job_id'])):
        worker = min(range(3),key=lambda i: loads[i])
        j['worker'] = worker
        loads[worker] += j['estimated_seconds']
    jobs_out.sort(key=lambda j:(j['worker'],j['dataset'],j['project_id'],j['history_size'],j['regime'],j['source_budget'],j['seed']))
    atomic_csv(OUT/'configuration_plan.csv',pd.DataFrame(configs_out))
    atomic_csv(OUT/'training_plan.csv',pd.DataFrame(jobs_out))
    meta = {'protocol':'three_seed_full_primary_v1','post_analysis_revision':True,'seeds':[42,43,44], 'workers':3,'configurations':486,'existing_seed42_jobs':486,'existing_additional_jobs':32,'new_jobs':940,'new_estimator_evaluations':1880,'original_freeze':'float64_corrected_v2','script_sha256':sha256(Path(__file__)), 'configuration_plan_sha256':sha256(OUT/'configuration_plan.csv'),'training_plan_sha256':sha256(OUT/'training_plan.csv'),'source_sha256':sha256(SOURCE),'backbone':backbone,'training':training,'input_provenance':hist['inputs'],'historical_seed_protocol_sha256':sha256(OLD_SEEDS/'protocol.json'),'original_results_overwritten':False}
    atomic_json(OUT/'plan.json',meta)
    df=pd.DataFrame(jobs_out)
    print('\n=== STEP 06 PLAN PASSED ===')
    print(df.groupby('worker').agg(jobs=('job_id','size'),estimated_hours=('estimated_seconds',lambda s:s.sum()/3600)).round(2).to_string())
    print('Existing seed 42 jobs: 486 | Reused extra jobs: 32 | New jobs: 940')
    print('GPU hours are approximate scheduling estimates, not measured full-matrix runtime.')
    print('Output:',OUT)


def read_plan():
    meta=json.loads((OUT/'plan.json').read_text())
    assert meta['script_sha256']==sha256(Path(__file__)), 'Script differs from frozen plan.'
    for f,k in [('configuration_plan.csv','configuration_plan_sha256'),('training_plan.csv','training_plan_sha256')]:
        assert sha256(OUT/f)==meta[k], f'Plan changed: {f}'
    conf=pd.read_csv(OUT/'configuration_plan.csv')
    jobs=pd.read_csv(OUT/'training_plan.csv')
    assert len(conf)==486 and len(jobs)==940 and jobs.job_id.is_unique
    return meta,conf,jobs


def setup_gpu(backbone, training):
    # Original functions depend on these module globals.
    global torch, transformers, nn, F, TensorDataset, DataLoader, Normal
    global BertTokenizerFast, BertModel, get_linear_schedule_with_warmup
    global DEVICE, MODEL_NAME, REVISION, MAX_LEN, USE_BF16, SEED
    global BATCH_SIZE, LEARNING_RATE, STAGE1_EPOCHS, PPO_EPOCHS, PPO_LR
    global PPO_BATCH, PPO_UPDATES, ACTION_STD, PPO_CLIP, VALUE_COEF, LOG_CAP
    import torch
    import transformers
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import TensorDataset, DataLoader
    from torch.distributions import Normal
    from transformers import BertTokenizerFast, BertModel, get_linear_schedule_with_warmup
    assert torch.cuda.is_available(), 'Enable L4 GPU.'
    assert 'L4' in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported()
    assert str(torch.__version__)==backbone['torch_version']
    assert transformers.__version__==backbone['transformers_version']
    DEVICE=torch.device('cuda'); MODEL_NAME=backbone['backbone']; REVISION=backbone['revision']; MAX_LEN=backbone['max_length']
    USE_BF16=True; SEED=42
    BATCH_SIZE=training['batch_size']; LEARNING_RATE=training['learning_rate']; STAGE1_EPOCHS=training['stage1_epochs']; PPO_EPOCHS=training['ppo_epochs']; PPO_LR=training['ppo_learning_rate']
    PPO_BATCH=256; PPO_UPDATES=3; ACTION_STD=0.22; PPO_CLIP=0.20; VALUE_COEF=0.20; LOG_CAP=float(np.log1p(1e7))
    assert (STAGE1_EPOCHS,PPO_EPOCHS,BATCH_SIZE)==(3,8,16)
    parts=re.split(r'(?m)^={70}\nORIGINAL NOTEBOOK CELL INDEX: (\d+)\n={70}\n',SOURCE.read_text(encoding='utf-8'))
    cells={int(parts[i]):parts[i+1].strip() for i in range(1,len(parts),2)}
    required={36:['set_seed','SPERTStage1'],37:['training_weights','train_stage1'],38:['SPERTPPOHead','extract_states','train_ppo','predict_ppo'],39:['run_spert_job']}
    for index,names in required.items():
        nodes=[n for n in ast.parse(cells[index]).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
        assert {n.name for n in nodes}==set(names)
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),f'original_spert_cell_{index}','exec'),globals())
    print('GPU environment and recovered training functions: VERIFIED',flush=True)


def make_train(roles,row):
    train=train_candidates(roles,int(row['history_size']),row['regime'],row['source_budget'])[row['training_order']]
    test=roles['test']
    audit_split(train,test)
    assert len(train)==int(row['training_size']) and len(test)==int(row['test_size'])
    assert ids_digest(train,test)==row['ids_sha256']
    return train,test


def worker(worker_id):
    global tokens, token_index, SPERT_RUN
    meta,conf,jobs=read_plan()
    registry=checked_registry(); hist,backbone,training=configs(registry)
    assert backbone==meta['backbone'] and training==meta['training']
    setup_gpu(backbone,training)
    work=jobs[jobs.worker.eq(worker_id)]
    assert len(work)>0
    wdir=OUT/f'worker_{worker_id}'
    wdir.mkdir(exist_ok=True)
    # Do not launch the same worker ID in two runtimes simultaneously.
    tokenizer=BertTokenizerFast.from_pretrained(MODEL_NAME,revision=REVISION)
    environment={'gpu':torch.cuda.get_device_name(0),'torch':str(torch.__version__),'transformers':transformers.__version__,'numpy':np.__version__,'pandas':pd.__version__,'cuda':torch.version.cuda,'bf16':True}
    print(json.dumps(environment),flush=True)
    count=0
    for name, group in work.groupby('dataset',sort=False):
        data,manifest,canonical=load_dataset(name,registry,hist)
        tokens=tokenizer(data.title.fillna('').tolist(),data.description.fillna('').tolist(),truncation=True,padding='max_length',max_length=MAX_LEN,return_tensors='pt')
        token_index=pd.Series(np.arange(len(data)),index=data.issue_id)
        SPERT_RUN=wdir/name/'checkpoints'
        # Validate one inexpensive historical seed-42 sentinel for each dataset in this runtime.
        sentinel=conf[(conf.dataset.eq(name)) & conf.regime.eq('LO') & conf.history_size.eq(200)].iloc[0].to_dict()
        roles=get_roles(data,manifest,int(sentinel['project_id']))
        train,test=make_train(roles,sentinel)
        # Unique sentinel phase forces a fresh check on each runtime launch.
        phase='sentinel_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        fresh=run_spert_job(train,test,int(sentinel['project_id']),200,'LO','none',stage1_epochs=STAGE1_EPOCHS,ppo_epochs=PPO_EPOCHS,seed=42,phase=phase)
        fresh=validate_block(fresh,sentinel,test,42,len(train))
        ref=canonical[canonical.project_id.eq(sentinel['project_id']) & canonical.history_size.eq(200) & canonical.regime.eq('LO') & canonical.source_budget.eq('none')]
        delta,passed=compare(fresh,ref)
        atomic_json(wdir/f'{name}_{phase}.json',{'numerical_pass':passed,'max_prediction_difference':delta,'environment':environment})
        assert passed, f'{name} seed-42 sentinel failed: {delta}'
        print(name,'seed-42 sentinel PASSED',delta,flush=True)
        for pid, pjobs in group.groupby('project_id',sort=False):
            roles=get_roles(data,manifest,int(pid))
            for row in pjobs.to_dict('records'):
                seed=int(row['seed']); train,test=make_train(roles,row)
                dest=wdir/(row['job_id']+'.csv'); receipt=wdir/(row['job_id']+'.json')
                if receipt.exists():
                    r=json.loads(receipt.read_text())
                    assert r['sha256']==sha256(dest) and r['job_id']==row['job_id']
                    validate_block(read_csv(dest),row,test,seed,len(train))
                    status='RESTORED'
                else:
                    start=time.perf_counter()
                    block=run_spert_job(train,test,int(pid),int(row['history_size']),row['regime'],row['source_budget'],stage1_epochs=STAGE1_EPOCHS,ppo_epochs=PPO_EPOCHS,seed=seed,phase='primary_three_seed_v1')
                    block=validate_block(block,row,test,seed,len(train))
                    block['dataset']=name
                    atomic_csv(dest,block)
                    atomic_json(receipt,{'job_id':row['job_id'],'sha256':sha256(dest),'runtime_seconds':time.perf_counter()-start,'environment':environment,'worker':worker_id,'training_ids_sha256':row['ids_sha256']})
                    status='COMPLETED'
                count+=1
                print(f'WORKER {worker_id} | {count}/{len(work)} | {row["job_id"]} | {status}',flush=True)
        del data,manifest,canonical,tokens,token_index
        gc.collect();torch.cuda.empty_cache()
    assert count==len(work)
    print(f'WORKER {worker_id}: PASSED ({count}/{len(work)})',flush=True)


def status():
    _,_,jobs=read_plan()
    for w,g in jobs.groupby('worker'):
        folder=OUT/f'worker_{w}'
        complete=sum((folder/(j+'.csv')).exists() and (folder/(j+'.json')).exists() for j in g.job_id)
        print(f'Worker {w}: {complete}/{len(g)} job receipts present (final validation pending)')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['plan','worker','status'])
    p.add_argument('--worker',type=int,choices=[0,1,2])
    args=p.parse_args()
    if args.action=='plan': plan()
    elif args.action=='status': status()
    else:
        assert args.worker is not None, 'Specify --worker 0, 1 or 2.'
        worker(args.worker)
