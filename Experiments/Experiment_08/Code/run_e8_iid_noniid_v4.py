#!/usr/bin/env python3
"""E8 IID vs label-skew non-IID: v4 federated training, TRAIN/validation ONLY.

Use the EXISTING E12 'full' arm unchanged for local selection, local retraining,
original risk/resource schedules, and mask-aware aggregation; only partition policy
changes. The partition-controlled protocol is new, so its scores must NOT be
merged with historical E12 scores. No TEST CSV is loaded.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[3]
CORE=PROJECT/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
E12=PROJECT/'DMSFA_Experiments/Experiment_12/Code'
for path,detail in [(CORE/'dmsfa_core.py','original v4 core'),(E12/'run_e12_ablation.py','existing E12 full variant')]:
    if not path.is_file():raise SystemExit(f'Missing {detail}: {path}')
sys.path.insert(0,str(CORE));sys.path.insert(0,str(E12))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import jensenshannon
from sklearn.preprocessing import LabelEncoder, StandardScaler
from dmsfa_core import (IDSMLP,seed_all,feature_costs,calc_local_mi,feature_rank,
                        evaluate,mask_aware_aggregate)
from run_dmsfa_fl import prepare_disjoint_validation
from run_e12_ablation import select_and_train

REGIMES=('iid','noniid')


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixed_pools(labels, seed, val_fraction=.20):
    """Fixed class-stratified TRAIN/local-validation split shared across regimes.

    One-row classes go to TRAIN; there is NO overlap or reliance on TEST.
    """
    rng=np.random.default_rng(seed+803)
    train=[];val=[]
    for cl in np.unique(labels):
        idx=np.flatnonzero(labels==cl).copy();rng.shuffle(idx)
        n_val=int(np.clip(round(len(idx)*val_fraction),1,len(idx)-1)) if len(idx)>1 else 0
        val.extend(idx[:n_val].tolist());train.extend(idx[n_val:].tolist())
    tr=np.asarray(sorted(train),dtype=np.int64);va=np.asarray(sorted(val),dtype=np.int64)
    assert len(tr)+len(va)==len(labels) and not np.intersect1d(tr,va).size
    return tr,va


def balanced_assign(labels,n_clients,regime,seed,alpha=.3,existing_weights=None):
    """Label-skew Dirichlet with exactly matched client sample capacities.

    Cap-aware multinomial allocations put EACH row in exactly one client. We
    return class-to-client affinities so validation receives similar skew, while
    IID/nonIID share *identical* pooled train and local validation examples.
    """
    if regime not in REGIMES:raise ValueError('Unknown regime')
    if n_clients<2 or len(labels)<n_clients:raise ValueError('Not enough rows')
    if not 0<alpha:raise ValueError('Dirichlet alpha must be positive')
    rng=np.random.default_rng(seed)
    sizes=np.full(n_clients,len(labels)//n_clients,dtype=int)
    sizes[:len(labels)%n_clients]+=1
    remaining=sizes.copy()
    ids=[[] for _ in range(n_clients)]
    class_ids=np.unique(labels)
    affinities={} if existing_weights is None else existing_weights
    # Largest labels first; small labels fill the residual capacities.
    order=sorted(class_ids,key=lambda cl:(-int(np.sum(labels==cl)),int(cl)))
    for cl in order:
        idx=np.flatnonzero(labels==cl).copy();rng.shuffle(idx)
        if existing_weights is None:
            affinity=(np.ones(n_clients,dtype=float) if regime=='iid'
                      else rng.dirichlet(np.full(n_clients,alpha)))
            affinities[int(cl)]=affinity
        else:
            affinity=np.asarray(affinities[int(cl)],dtype=float)
        allocated=np.zeros(n_clients,dtype=int);todo=len(idx)
        while todo:
            avail=remaining>0
            if not np.any(avail):raise AssertionError('Assignment capacity exhausted')
            weights=affinity*avail
            if float(weights.sum())<=0:weights=avail.astype(float)
            proposal=rng.multinomial(todo,weights/weights.sum())
            accepted=np.minimum(proposal,remaining)
            if accepted.sum()==0:
                accepted[np.flatnonzero(avail)[0]]=1
            remaining-=accepted;allocated+=accepted;todo-=int(accepted.sum())
        start=0
        for cid,n in enumerate(allocated):
            ids[cid].extend(idx[start:start+int(n)].tolist());start+=int(n)
        assert start==len(idx)
    if np.any(remaining) or sum(map(len,ids))!=len(labels):raise AssertionError('Rows lost')
    all_indices=np.concatenate([np.asarray(x,dtype=int) for x in ids])
    if len(np.unique(all_indices))!=len(labels):raise AssertionError('Duplicate assignment')
    return [np.asarray(sorted(x),dtype=int) for x in ids],affinities


def build_clients(data_dir, seed, regime, n_clients, alpha, cert_fraction):
    """Read exactly train.csv and validation.csv; never read splits/test.csv."""
    split=Path(data_dir)/'splits'
    tr_path=split/'train.csv';glob_path=split/'validation.csv'
    if not tr_path.is_file() or not glob_path.is_file():
        raise FileNotFoundError(f'Missing fixed global TRAIN / validation in {split}')
    global_train=pd.read_csv(tr_path);global_val=pd.read_csv(glob_path)
    if global_train.columns.tolist()!=global_val.columns.tolist():raise ValueError('TRAIN/validation columns differ')
    if 'Label' not in global_train:raise ValueError('Missing Label')
    features=[c for c in global_train if c!='Label']
    for df in (global_train,global_val):
        if df.isna().any().any():raise ValueError('Missing data')
        if not np.isfinite(df[features].to_numpy(dtype=np.float64)).all():raise ValueError('Nonfinite features')
    enc=LabelEncoder().fit(global_train['Label'].astype(str).str.strip())
    if not set(global_val['Label'].astype(str).str.strip()).issubset(set(enc.classes_)):
        raise ValueError('Global validation labels unseen in TRAIN')
    X=global_train[features].to_numpy(dtype=np.float64)
    y=enc.transform(global_train['Label'].astype(str).str.strip())
    train_pool,val_pool=fixed_pools(y,seed)
    # Reseeding per pool makes IID and nonIID comparable, while training and
    # local validation sets are strictly disjoint across regimes.
    train_parts,aff=balanced_assign(y[train_pool],n_clients,regime,seed+1001,alpha)
    val_parts,_=balanced_assign(y[val_pool],n_clients,regime,seed+2003,alpha,aff)
    scaler=StandardScaler().fit(X[train_pool])  # NEVER validation or TEST
    Xtrain=scaler.transform(X[train_pool]).astype(np.float32)
    Xlocal=scaler.transform(X[val_pool]).astype(np.float32)
    Xreport=scaler.transform(global_val[features].to_numpy(dtype=np.float64)).astype(np.float32)
    yreport=enc.transform(global_val['Label'].astype(str).str.strip())
    clients=[];audit=[]
    global_freq=np.bincount(y[train_pool],minlength=len(enc.classes_)).astype(float)
    global_prob=global_freq/global_freq.sum()
    for cid,(t,v) in enumerate(zip(train_parts,val_parts)):
        if not len(t) or len(v)<3:raise ValueError(f'Client {cid}: insufficient samples')
        if len(np.unique(y[train_pool[t]]))<2:
            raise ValueError(f'Client {cid}: only one training class; change alpha')
        clients.append({'X_train':Xtrain[t].copy(),'y_train':y[train_pool[t]].copy(),
                        'X_val':Xlocal[v].copy(),'y_val':y[val_pool[v]].copy()})
        counts=np.bincount(y[train_pool[t]],minlength=len(enc.classes_))
        prob=counts/counts.sum()
        audit.append({'regime':regime,'client':cid,'train_rows':len(t),'local_validation_rows':len(v),
             'train_classes_present':int(np.count_nonzero(counts)),
             'train_js_divergence_bits':float(jensenshannon(prob,global_prob,base=2.)**2),
             'majority_class_fraction':float(prob.max()),
             'train_class_counts_json':json.dumps(counts.tolist()),
             'train_pool_indices_sha256':hashlib.sha256(train_pool[t].tobytes()).hexdigest()})
    # Keep the pooled samples (and scaling) exactly identical across regimes.
    pool_signature={
      'train_source_sha256':file_hash(tr_path),'global_validation_source_sha256':file_hash(glob_path),
      'train_pool_indices_sha256':hashlib.sha256(train_pool.tobytes()).hexdigest(),
      'local_val_pool_indices_sha256':hashlib.sha256(val_pool.tobytes()).hexdigest(),
      'scaler_mean_sha256':hashlib.sha256(scaler.mean_.tobytes()).hexdigest(),
      'total_client_training_rows':int(sum(len(c['y_train']) for c in clients)),
      'total_client_local_validation_rows':int(sum(len(c['y_val']) for c in clients))}
    prepare_disjoint_validation(clients,seed,cert_fraction)
    return features,enc,clients,Xreport,yreport,audit,pool_signature


def state_hash(state):
    h=hashlib.sha256()
    for name in sorted(state):
        h.update(name.encode());h.update(state[name].numpy().tobytes())
    return h.hexdigest()


def visualise(output,df,client_audit):
    if len(df):
        fig,ax=plt.subplots(figsize=(7.1,4.3))
        ax.plot(df['round'],df['global_union_macro_f1'],marker='o',label='Global-val union mask')
        ax.plot(df['round'],df['mean_global_validation_client_mask_f1'],marker='s',
                label='Global-val mean client masks')
        ax.plot(df['round'],df['mean_independent_local_certification_macro_f1'],marker='^',
                label='Mean local certification (different distributions)')
        ax.set(xlabel='Federated round',ylabel='Macro-F1',title='E8 — current v4 federated quality (validation only)')
        ax.set_ylim(0,1);ax.legend(fontsize=8);ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(output/'E8_quality_by_round.png',dpi=160);plt.close(fig)
        fig,ax=plt.subplots(figsize=(7.1,4.0))
        ax.plot(df['round'],df['mean_client_features'],marker='o');ax.set(
           xlabel='Federated round',ylabel='Mean selected feature count',title='E8 — mean features by FL round')
        ax.grid(alpha=.2);fig.tight_layout();fig.savefig(output/'E8_features_by_round.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.1,4.0))
    ax.bar([str(x['client']) for x in client_audit],[x['train_js_divergence_bits'] for x in client_audit])
    ax.set(xlabel='Client',ylabel='Jensen–Shannon divergence (bits)',title='Client train-label divergence vs pooled TRAIN')
    fig.tight_layout();fig.savefig(output/'E8_partition_divergence.png',dpi=160);plt.close(fig)


def report_text(args,summary,pool,audit):
    return f'''# E8 — {args.regime.upper()} v4 federated training (validation only)

- Seed **{args.seed}**, rounds **{args.rounds}**, local epochs **{args.epochs}**, clients **{args.clients}**.
- Federated protocol: original v4 E12 **full** selector (quality-first bounded retraining, local MI, simulated resources and risks, mask-aware FC1 aggregation).
- IID = capacity-balanced approximately uniform class allocation. nonIID = **Dirichlet label affinities** alpha **{args.alpha}**, capacity-balanced so client sample sizes match IID.
- Both regimes use **identical original global TRAIN, identical fixed pooled train/local-val split, identical scaler fitted on pooled train, identical global validation, initialization and training seed schedule**.
- Local selection and independent certification are disjoint *within each regime*; each client's certification distribution is intentionally regime-dependent, so local-cert scores should not alone be used to infer a fair global difference.
- Global validation is REPORTING ONLY. It is not used for choosing masks, hyperparameters, or checkpoints. Final held-out TEST is never accessed.

| Final round metric | Value |
|---|---:|
| Global validation Macro-F1 — union mask (optimistic deployment reference) | {summary['global_union_macro_f1']:.5f} |
| Global validation Macro-F1 — mean individual client masks (same reference population) | {summary['mean_global_validation_client_mask_f1']:.5f} |
| Mean independent local certification Macro-F1 (regime-dependent distributions) | {summary['mean_independent_local_certification_macro_f1']:.5f} |
| Worst local certification Macro-F1 | {summary['worst_client_certification_macro_f1']:.5f} |
| Mean selected features | {summary['mean_client_features']:.2f} |
| Client-round quality target successes | {summary['all_round_quality_successes']} / {args.rounds*args.clients} |
| Simulated resource-budget violations | {summary['all_round_resource_violations']} |
| Mean label-distribution JS divergence (bits) | {float(np.mean([x['train_js_divergence_bits'] for x in audit])):.5f} |
| Mean number of local TRAIN classes | {float(np.mean([x['train_classes_present'] for x in audit])):.2f} |

**Boundaries:** All resource costs are simulated. The v4 selector is not an Eq18 globally optimal minimum-sufficient solver. Non-IID partition is synthetic *label skew*, not genuine deployment/client domain shift. Global union evaluation and independent client-mask evaluation are different estimands. Existing E12 results use different client splits and are NOT directly numerically comparable. These are exploratory validation results, not a final paper TEST claim or Fed-FeRe reproduction.

See `manifest.json`, `client_round_metrics.csv`, `round_metrics.csv`, `partition_audit.csv`, `mask_history.json`, `final_model.pt`, and PNGs.
'''


def run(args):
    if args.regime not in REGIMES:raise ValueError('Unknown partition regime')
    if args.rounds<1 or args.epochs<1 or args.candidate_trainings<2 or args.clients<2:
        raise ValueError('Invalid experiment settings')
    if not (0<args.cert_fraction<1 and 0<args.alpha and args.min_features<=args.starting_features<=args.max_features):
        raise ValueError('Invalid validation/feature settings')
    torch.set_num_threads(args.torch_threads);seed_all(args.seed)
    dev=torch.device('mps' if args.device in ('auto','mps') and torch.backends.mps.is_available() else 'cpu')
    if args.device=='mps' and dev.type!='mps':raise RuntimeError('MPS unavailable')
    tag=f'seed{args.seed}_{args.rounds}r_{args.epochs}e_cand{args.candidate_trainings}_alpha{args.alpha:g}_clients{args.clients}'
    output=Path(args.output_root)/tag/args.regime
    if (output/'RUN_COMPLETE.txt').exists():
        if args.resume:
            print(f'SKIP completed E8 {args.regime} {output}',flush=True);return output
        raise FileExistsError(f'Completed E8 already exists: {output}')
    if output.exists():raise FileExistsError(f'Existing incomplete E8 — refusing overwrite: {output}')
    output.mkdir(parents=True,exist_ok=False)
    (output/'RUN_INCOMPLETE.txt').write_text('Experiment is incomplete; do not aggregate.\n')
    print(f'E8 v4 FULL FEDERATED: regime={args.regime} seed={args.seed} clients={args.clients} rounds={args.rounds} epochs={args.epochs} device={dev}',flush=True)
    print('TRAIN + global validation ONLY. Equal pooled data/scaler/initializer between regimes. TEST NOT READ.',flush=True)
    start=time.perf_counter()
    names,enc,clients,Xv,yv,audit,pool=build_clients(args.data_dir,args.seed,args.regime,args.clients,args.alpha,args.cert_fraction)
    if not (1<=args.min_features<=args.max_features<=len(names)):
        raise ValueError('Feature bounds incompatible with dataset')
    costs=feature_costs(names)
    ranking=[feature_rank(calc_local_mi(c['X_train'],c['y_train'],args.seed+cid)) for cid,c in enumerate(clients)]
    # Partitioning uses numpy Generator rather than global torch RNG; seed_all
    # ensures the initial model is exactly the same in either regime.
    seed_all(args.seed)
    model=IDSMLP(len(names),len(enc.classes_)).to(dev)
    initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    initial_hash=state_hash(initial);state=copy.deepcopy(initial)
    manifest={'time_utc':datetime.now(timezone.utc).isoformat(),'regime':args.regime,
      'config':vars(args),'source_sha256':{str(p.relative_to(PROJECT)):file_hash(p) for p in [Path(__file__),CORE/'dmsfa_core.py',CORE/'quality_first_formulation.py',E12/'run_e12_ablation.py']},
      'pool_signature':pool,'initial_model_sha256':initial_hash,'data_sources':['splits/train.csv','splits/validation.csv'],
      'no_test_access':True,'features':names,'classes':enc.classes_.tolist(),'model_layers':[len(names),64,32,len(enc.classes_)],
      'partition_protocol':f'fixed global stratified 80:20 TRAIN/local-val; capacity-balanced IID vs Dirichlet label affinities alpha={args.alpha:g}; disjoint selection/cert fraction={args.cert_fraction:g}',
      'local_selector':'unchanged existing E12 full-v4 select_and_train; bounded multiple candidate retrainings per client-round',
      'comparison_caveat':'New re-partition protocol; not directly comparable to E12 original client CSV partition scores.'}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2,default=str))
    pd.DataFrame(audit).to_csv(output/'partition_audit.csv',index=False)
    rows=[];round_rows=[];history=[];frozen={}
    for rnd in range(args.rounds):
        states=[];masks=[];weights=[]
        for cid,c in enumerate(clients):
            mask,update,log=select_and_train('full',rnd,cid,c,state,ranking[cid],costs,
                                             len(enc.classes_),dev,args,frozen)
            log.update(regime=args.regime,seed=args.seed,train_rows=len(c['y_train']),
                selection_rows=len(c['y_select']),certification_rows=len(c['y_cert']))
            rows.append(log)
            if mask is None:continue
            states.append(update);masks.append(mask);weights.append(len(c['y_train']))
            history.append({'round':rnd+1,'client':cid,'feature_indices':np.flatnonzero(mask).tolist()})
        if not states:raise RuntimeError(f'Round {rnd+1}: no feasible client update')
        state=mask_aware_aggregate(states,weights,masks,state)
        union=np.logical_or.reduce(masks)
        union_f1=evaluate(state,Xv,yv,union,len(enc.classes_),dev)['macro_f1']
        # SAME fixed external-to-local-but-internal-to-project validation pool
        # for BOTH regimes and each client's exact deployable selected mask.
        global_mask_scores=[evaluate(state,Xv,yv,mask,len(enc.classes_),dev)['macro_f1'] for mask in masks]
        active=[r for r in rows if r['round']==rnd+1 and 'certification_macro_f1' in r]
        record={'regime':args.regime,'seed':args.seed,'round':rnd+1,'active_clients':len(active),
          'global_union_macro_f1':float(union_f1),
          'mean_global_validation_client_mask_f1':float(np.mean(global_mask_scores)),
          'worst_global_validation_client_mask_f1':float(np.min(global_mask_scores)),
          'mean_independent_local_certification_macro_f1':float(np.mean([r['certification_macro_f1'] for r in active])),
          'worst_client_certification_macro_f1':float(np.min([r['certification_macro_f1'] for r in active])),
          'mean_client_features':float(np.mean([r['selected_features'] for r in active])),
          'union_features':int(union.sum()),
          'resource_violations':int(sum(r['original_budget_violation'] for r in active)),
          'absolute_quality_successes':int(sum(r['absolute_quality_met'] for r in active)),
          'mean_selector_seconds':float(np.mean([r['selector_seconds'] for r in active]))}
        round_rows.append(record)
        pd.DataFrame(rows).to_csv(output/'client_round_metrics.csv',index=False)
        pd.DataFrame(round_rows).to_csv(output/'round_metrics.csv',index=False)
        (output/'mask_history.json').write_text(json.dumps(history,indent=2))
        print(f"  round {rnd+1}/{args.rounds}: global-mask F1={record['mean_global_validation_client_mask_f1']:.5f} union F1={union_f1:.5f} local-cert F1={record['mean_independent_local_certification_macro_f1']:.5f} features={record['mean_client_features']:.2f} target={record['absolute_quality_successes']}/{len(active)} budget_violation={record['resource_violations']}",flush=True)
    torch.save(state,output/'final_model.pt')
    summary={**round_rows[-1],'all_round_resource_violations':int(sum(z['resource_violations'] for z in round_rows)),
       'all_round_quality_successes':int(sum(z['absolute_quality_successes'] for z in round_rows)),
       'mean_train_js_divergence_bits':float(np.mean([x['train_js_divergence_bits'] for x in audit])),
       'mean_train_classes':float(np.mean([x['train_classes_present'] for x in audit])),
       'model_init_sha256':initial_hash,'pool_signature':pool,'elapsed_wall_seconds':time.perf_counter()-start,
       'complete':True}
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    visualise(output,pd.DataFrame(round_rows),audit)
    (output/'E8_FEDERATED_REPORT.md').write_text(report_text(args,summary,pool,audit))
    (output/'RUN_INCOMPLETE.txt').unlink()
    (output/'RUN_COMPLETE.txt').write_text('Complete E8 v4 federated validation-only arm. TEST not read.\n')
    print(f"COMPLETE E8 {args.regime}: fixed-global-mask F1={summary['mean_global_validation_client_mask_f1']:.5f}, JS={summary['mean_train_js_divergence_bits']:.5f}, report {output/'E8_FEDERATED_REPORT.md'}",flush=True)
    return output


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--regime',required=True,choices=REGIMES)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--rounds',type=int,default=5)
    ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--candidate-trainings',type=int,default=12)
    ap.add_argument('--candidate-batch',type=int,default=3)
    ap.add_argument('--max-additions',type=int,default=16)
    ap.add_argument('--max-swaps',type=int,default=2)
    ap.add_argument('--starting-features',type=int,default=23)
    ap.add_argument('--min-features',type=int,default=6)
    ap.add_argument('--max-features',type=int,default=39)
    ap.add_argument('--quality-min',type=float,default=.5)
    ap.add_argument('--quality-max',type=float,default=.7)
    ap.add_argument('--qf-w-cost',type=float,default=.005)
    ap.add_argument('--qf-w-deficit',type=float,default=.75)
    ap.add_argument('--soft-eps-low',type=float,default=.01)
    ap.add_argument('--soft-eps-high',type=float,default=.04)
    ap.add_argument('--batch-size',type=int,default=64)
    ap.add_argument('--learning-rate',type=float,default=.001)
    ap.add_argument('--cert-fraction',type=float,default=.5)
    ap.add_argument('--loss',choices=['standard','balanced'],default='balanced')
    ap.add_argument('--clients',type=int,default=10)
    ap.add_argument('--alpha',type=float,default=.3)
    ap.add_argument('--data-dir',default=str(PROJECT/'data/processed'))
    ap.add_argument('--output-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_08/Results/IID_nonIID_v4'))
    ap.add_argument('--device',choices=['auto','mps','cpu'],default='auto')
    ap.add_argument('--torch-threads',type=int,default=2)
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args(argv)
    run(args)


if __name__=='__main__':main()
