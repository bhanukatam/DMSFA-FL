#!/usr/bin/env python3
"""Exploratory post-aggregation client-mask repair for EXISTING E7 CICIoT2023 runs.

Only client X_select chooses masks. X_cert and global VALIDATION are scored AFTER
masks are frozen. Neither original training nor TEST files are touched.

This is a NEW formulation component: global-model-aligned bounded swap refinement,
NOT original Eq.18 optimality nor a substitute for a clean independent evaluation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

PROJECT = Path(__file__).resolve().parents[3]
E7CODE = PROJECT / 'DMSFA_Experiments/Experiment_07/Code'
sys.path.insert(0,str(E7CODE))
from run_e7_binary_multiclass_v4 import (IDSMLP, prepare_task, feature_costs,
    state_hash, sha_file)

SEEDS = (42, 123, 456, 789, 2026)


def stable_mask_search(mask, costs, budget, salience, evaluate_mask, *,
                       swaps=2, remove_pool=5, add_pool=8, min_gain=0.001):
    """Deterministic bounded 1-for-1 swaps; does not use global-validation labels.

    Selection quality is from a *caller-supplied* scoring function. All accepted
    swaps have exactly the original cardinality and cost no greater than both the
    original cost and given budget. Returns mask, scores and number of evaluations.
    """
    mask=np.asarray(mask,dtype=bool).copy()
    costs=np.asarray(costs,dtype=float)
    salience=np.asarray(salience,dtype=float)
    if mask.ndim!=1 or costs.shape!=mask.shape or salience.shape!=mask.shape or not mask.any():
        raise ValueError('invalid mask or feature arrays')
    if not np.isfinite(costs).all() or (costs<=0).any() or not np.isfinite(salience).all():
        raise ValueError('nonfinite feature costs/salience')
    if min(swaps,remove_pool,add_pool)<1 or min_gain<0:
        raise ValueError('invalid search caps')
    original_cost=float(costs[mask].sum())
    if original_cost>budget+1e-7:raise ValueError('source mask violates modeled budget')
    cache={};seen=0
    def score(candidate):
        nonlocal seen
        key=tuple(np.flatnonzero(candidate))
        if key not in cache:
            value=float(evaluate_mask(candidate))
            if not np.isfinite(value) or not 0<=value<=1:
                raise ValueError('invalid candidate score')
            cache[key]=value;seen+=1
        return cache[key]
    baseline=score(mask);best=baseline
    trace=[]
    for step in range(swaps):
        inactive=np.flatnonzero(~mask)
        active=np.flatnonzero(mask)
        if not len(inactive):break
        candidate_add=sorted(inactive,key=lambda i:(-salience[i],i))[:add_pool]
        candidate_remove=sorted(active,key=lambda i:(salience[i],i))[:remove_pool]
        result=None
        for add in candidate_add:
            for remove in candidate_remove:
                trial=mask.copy();trial[remove]=False;trial[add]=True
                c=float(costs[trial].sum())
                if c>min(budget,original_cost)+1e-7:continue
                q=score(trial)
                # Fixed selection data; minimum gain discourages noise-fitting.
                if q>=best+min_gain-1e-12:
                    tie=(-q,c,remove,add)
                    if result is None or tie<result[0]:result=(tie,trial,add,remove,q,c)
        if result is None:break
        _,mask,add,remove,best,c=result
        trace.append({'step':step+1,'added':int(add),'removed':int(remove),
                      'selection_macro_f1':best,'modeled_cost':c})
    return mask, {'original_selection_f1':baseline,'refined_selection_f1':best,
                  'candidate_evaluations':seen,'swaps_accepted':len(trace),
                  'trace':trace,'cost':float(costs[mask].sum())}


def predictor(state,d,classes,device):
    model=IDSMLP(d,classes).to(device)
    model.load_state_dict(state)
    model.eval()
    @torch.no_grad()
    def predict(X,mask,batch=2048):
        p=[]
        for i in range(0,len(X),batch):
            v=np.asarray(X[i:i+batch],dtype=np.float32)*np.asarray(mask,dtype=np.float32)[None,:]
            t=torch.from_numpy(v).to(device)
            p.append(model(t).argmax(-1).cpu().numpy())
        if not p:raise ValueError('empty evaluation set')
        return np.concatenate(p)
    return predict


def macro(p,y,classes):
    return float(f1_score(y,p,labels=np.arange(classes),average='macro',zero_division=0))


def load_source_masks(path,clients,rounds,d):
    entries=json.loads((path/'mask_history.json').read_text())
    final=[e for e in entries if int(e['round'])==rounds]
    if len(final)!=clients:raise ValueError('missing or duplicate final-round client masks')
    found={}
    for e in final:
        cid=int(e['client']);idx=[int(x) for x in e['indices']]
        if cid in found or cid<0 or cid>=clients or not idx or len(idx)!=len(set(idx)) or min(idx)<0 or max(idx)>=d:
            raise ValueError('invalid final client mask')
        m=np.zeros(d,dtype=bool);m[idx]=True;found[cid]=m
    if set(found)!=set(range(clients)):raise ValueError('missing client IDs')
    return found


def load_state(path):
    try:return torch.load(path,map_location='cpu',weights_only=True)
    except TypeError:return torch.load(path,map_location='cpu')


def run(args):
    if args.seed not in SEEDS:raise ValueError('invalid seed')
    if not(1<=args.remove_pool<=39 and 1<=args.add_pool<=39 and 1<=args.swaps<=39):
        raise ValueError('invalid candidate limits')
    tag=f'seed{args.seed}_{args.rounds}r_{args.epochs}e_cand{args.candidate_trainings}_clients{args.clients}'
    base=Path(args.source_root)/tag/'multiclass'
    dmsfa=base/'dmsfa';fedavg=base/'full_fedavg'
    for f in (dmsfa/'RUN_COMPLETE.txt',dmsfa/'summary.json',dmsfa/'manifest.json',dmsfa/'final_model.pt',dmsfa/'mask_history.json',
              fedavg/'RUN_COMPLETE.txt',fedavg/'summary.json',fedavg/'manifest.json'):
        if not f.exists():raise FileNotFoundError('Required completed saved E7 source missing: '+str(f))
    ds=json.loads((dmsfa/'summary.json').read_text());fs=json.loads((fedavg/'summary.json').read_text())
    dm=json.loads((dmsfa/'manifest.json').read_text());fm=json.loads((fedavg/'manifest.json').read_text())
    if not ds.get('complete') or not fs.get('complete') or ds['task']!='multiclass' or fs['task']!='multiclass':
        raise ValueError('incomplete or mismatched source')
    if ds['seed']!=args.seed or fs['seed']!=args.seed or ds['method']!='dmsfa' or fs['method']!='full_fedavg':
        raise ValueError('source method/seed mismatch')
    if dm['source_sha256']!=fm['source_sha256'] or dm['labels']!=fm['labels']:
        raise ValueError('control dataset/class mismatch')
    out=Path(args.output_root)/tag
    if (out/'RUN_COMPLETE.txt').exists():
        if args.resume:
            config=json.loads((out/'manifest.json').read_text())['config']
            if config!=vars(args):raise ValueError('refusing to resume with changed configuration')
            print('REUSE completed mask refinement:',out,flush=True)
            return json.loads((out/'summary.json').read_text())
        raise FileExistsError('completed output exists: '+str(out))
    if out.exists():raise FileExistsError('refusing to overwrite partial output: '+str(out))
    torch.set_num_threads(2)
    device=torch.device('mps' if args.device in ('auto','mps') and torch.backends.mps.is_available() else 'cpu')
    if args.device=='mps' and device.type!='mps':raise RuntimeError('MPS unavailable')
    start=time.perf_counter()
    names,original,labels,_,clients,Xglobal,yglobal,datasha=prepare_task(args.data_dir,args.seed,'multiclass',args.clients,args.cert_fraction)
    if datasha!=dm['source_sha256']:
        raise ValueError('current TRAIN/validation/client CSVs do not match E7 source')
    d=len(names); n=len(labels)
    if d!=39 or n!=34:raise ValueError('expected 39-feature, 34-class original task')
    masks=load_source_masks(dmsfa,args.clients,args.rounds,d)
    costs=feature_costs(names)
    global_state=load_state(dmsfa/'final_model.pt')
    pred=predictor(global_state,d,n,device)
    state_first_layer=global_state['fc1.weight'].numpy()
    # Match the historical mean of deployed-client-mask global-validation scores.
    initial_global=[macro(pred(Xglobal,masks[cid]),yglobal,n) for cid in range(args.clients)]
    before=float(np.mean(initial_global))
    historic=float(ds['mean_global_val_mask_macro_f1'])
    if abs(before-historic)>0.00015:
        raise RuntimeError(f'Baseline E7 reproduction failed: current {before} vs original {historic}')
    from run_e12_ablation import true_context
    rows=[];refined={}
    for cid,c in enumerate(clients):
        mask=masks[cid];source_cost=float(costs[mask].sum())
        # The source E7 uses the final round's simulated budget. Never increase cost.
        ctx=true_context(cid,args.rounds-1,args,costs)
        budget=float(ctx['budget'])
        if source_cost>budget+1e-7:raise RuntimeError('source final mask is over its budget')
        # Model-sensitivity weights from the frozen global checkpoint. Uses TRAIN
        # feature magnitudes only, not global-validation labels or TEST.
        W=state_first_layer
        salience=np.sum(np.abs(W),axis=0)*np.mean(np.abs(c['X_train']),axis=0)
        def assess(m):return macro(pred(c['X_select'],m),c['y_select'],n)
        new,rec=stable_mask_search(mask,costs,budget,salience,assess,
            swaps=args.swaps,remove_pool=args.remove_pool,add_pool=args.add_pool,min_gain=args.min_gain)
        if new.sum()!=mask.sum():raise AssertionError('feature count changed')
        if float(costs[new].sum())>min(budget,source_cost)+1e-7:raise AssertionError('budget violated')
        refined[cid]=new
        # Evaluate independent client-local cert AFTER mask selection. The
        # same population was already used in previous model development.
        cert_before=macro(pred(c['X_cert'],mask),c['y_cert'],n)
        cert_after=macro(pred(c['X_cert'],new),c['y_cert'],n)
        global_after=macro(pred(Xglobal,new),yglobal,n)
        row={'seed':args.seed,'client':cid,'original_features':int(mask.sum()),
             'new_features':int(new.sum()),'budget':budget,'original_cost':source_cost,
             'new_cost':float(costs[new].sum()),'original_selection_f1':rec['original_selection_f1'],
             'refined_selection_f1':rec['refined_selection_f1'],
             'original_local_cert_f1':cert_before,'refined_local_cert_f1':cert_after,
             'original_global_val_f1':initial_global[cid], 'refined_global_val_f1':global_after,
             'swaps_accepted':rec['swaps_accepted'],'candidate_evaluations':rec['candidate_evaluations']}
        rows.append(row)
        print(f' client {cid}: {int(mask.sum())} features, sel {row["original_selection_f1"]:.4f} -> {row["refined_selection_f1"]:.4f}, cert {cert_before:.4f}->{cert_after:.4f}, global {initial_global[cid]:.4f}->{global_after:.4f}',flush=True)
    after=float(np.mean([r['refined_global_val_f1'] for r in rows]))
    strongest_fedavg=float(fs['mean_global_val_mask_macro_f1'])
    target=1.05*strongest_fedavg
    summary={'seed':args.seed,'method':'DMSFA global-aligned mask refinement (NEW)',
             'original_dmsfa_global_val_macro_f1':before,
             'refined_dmsfa_global_val_macro_f1':after,
             'saved_full_fedavg_global_val_macro_f1':strongest_fedavg,
             'five_percent_target':target,
             'five_percent_achieved':bool(after>=target),
             'relative_change_vs_original_dmsfa_pct':100*(after/before-1),
             'relative_vs_fedavg_pct':100*(after/strongest_fedavg-1),
             'mean_original_features':float(np.mean([r['original_features'] for r in rows])),
             'mean_refined_features':float(np.mean([r['new_features'] for r in rows])),
             'mean_cert_f1_before':float(np.mean([r['original_local_cert_f1'] for r in rows])),
             'mean_cert_f1_after':float(np.mean([r['refined_local_cert_f1'] for r in rows])),
             'elapsed_wall_sec':time.perf_counter()-start,'no_test_access':True,
             'original_eq18_guarantee':False,'new_method':True,'complete':True}
    out.mkdir(parents=True,exist_ok=False)
    (out/'RUN_INCOMPLETE.txt').write_text('partial run\n')
    pd.DataFrame(rows).to_csv(out/'per_client_refinement.csv',index=False)
    (out/'refined_masks.json').write_text(json.dumps({str(i):np.flatnonzero(m).tolist() for i,m in refined.items()},indent=2))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    (out/'manifest.json').write_text(json.dumps({'config':vars(args),'source_model_sha256':sha_file(dmsfa/'final_model.pt'),
          'source_dmsfa_summary_sha256':sha_file(dmsfa/'summary.json'),
          'source_fedavg_summary_sha256':sha_file(fedavg/'summary.json'),
          'split_source_sha256':datasha,'select_only_tuning':True,
          'global_validation_used_for_selection':False,'TEST_used':False},indent=2))
    (out/'E7_REFINEMENT_REPORT.md').write_text(f'''# E7 global-model-aligned client-mask refinement — EXPLORATORY VALIDATION

- Source: exact completed 5r/3e/12-candidate original E7 seed {args.seed}.
- Initial model: **saved DMSFA final global state**; no new federated training.
- Tuning: client-local X_select only, bounded same-count swaps (up to {args.swaps}, shortlist {args.remove_pool} removals × {args.add_pool} additions).
- Reporting: local X_cert and preexisting global validation. Neither used to select swaps; prior research has repeatedly observed these sets, so no independent final test claim.
- Feature cost and count: never exceed original saved client mask or modeled budget. Original Eq. 18 quality targets not proven.
- Full-feature FedAvg: **unchanged saved E7 control**, which uses all 39 features and no refinement applicable.

| Metric | Macro-F1 |
|---|---:|
| Original DMSFA saved-model global validation | {before:.5f} |
| New DMSFA refined-mask global validation | **{after:.5f}** |
| Saved full-feature FedAvg global validation | {strongest_fedavg:.5f} |
| Required DMSFA to beat FedAvg by 5% | **{target:.5f}** |

- Relative DMSFA change: **{summary['relative_change_vs_original_dmsfa_pct']:+.2f}%**.
- Relative comparison vs FedAvg: **{summary['relative_vs_fedavg_pct']:+.2f}%**.
- +5% objective met in this one-seed exploratory validation: **{summary['five_percent_achieved']}**.
- Client mean local certification F1: {summary['mean_cert_f1_before']:.5f} → {summary['mean_cert_f1_after']:.5f} (not new held-out TEST).
- Mean selected features: {summary['mean_refined_features']:.2f} of 39. Host elapsed {summary['elapsed_wall_sec']:.1f}s.

**Limitations:** This is a NEW *post-aggregation deployment-mask repair* component, not the original DMSFA-v4 selector or Eq18 minimum-cost solution. It tunes deployment masks on local selection splits that participated in prior model development. Global validation and certification are previously reused research populations, not clean prospective tests. A gain is not valid as original Fed-FeRe superiority or proof of +5% in all experiments. Additional mask evaluation incurs computational overhead. No TEST, energy or network traffic measured.
''')
    (out/'RUN_INCOMPLETE.txt').unlink()
    (out/'RUN_COMPLETE.txt').write_text('Exploratory, validation only; TEST untouched\n')
    print(f'SEED {args.seed}: original DMSFA={before:.5f} refined={after:.5f}; FedAvg={strongest_fedavg:.5f}; 5%-threshold={target:.5f}; met={after>=target}',flush=True)
    print('REPORT:',out/'E7_REFINEMENT_REPORT.md',flush=True)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--candidate-trainings',type=int,default=12)
    p.add_argument('--clients',type=int,default=10)
    p.add_argument('--cert-fraction',type=float,default=.5)
    p.add_argument('--min-features',type=int,default=6)
    p.add_argument('--max-features',type=int,default=39)
    p.add_argument('--quality-min',type=float,default=.5)
    p.add_argument('--quality-max',type=float,default=.7)
    p.add_argument('--swaps',type=int,default=2)
    p.add_argument('--remove-pool',type=int,default=5)
    p.add_argument('--add-pool',type=int,default=8)
    p.add_argument('--min-gain',type=float,default=.001)
    p.add_argument('--data-dir',default=str(PROJECT/'data/processed'))
    p.add_argument('--source-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_07/Results/BinaryMulticlass_v4'))
    p.add_argument('--output-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_07/Results/GlobalAlignedMaskRefinement_v1'))
    p.add_argument('--device',choices=['auto','mps','cpu'],default='auto')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if not (0<args.cert_fraction<1):p.error('cert-fraction must be between 0 and 1')
    run(args)

if __name__=='__main__':main()
