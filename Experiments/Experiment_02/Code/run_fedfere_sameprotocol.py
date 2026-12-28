#!/usr/bin/env python3
"""CICIoT2023 Fed-FeRe-style same-MLP *adaptation*, validation-only.

Uses the existing E12 split, optimiser, training, and *pre-aggregation* independent
client certification. NOT a reproduction of Fed-FeRe's temporal GRU, original
client/dataset configuration, or unspecified original scoring details.

Modes:
  native_threshold:      common chi2 threshold mask, unconstrained, dense FedAvg.
  global_budget_cap:     common threshold mask, truncated to every client's
                         current simulated resource cap, dense FedAvg.
  chi2_count_matched:    train-only chi2 ranking with each client-round's selected
                         feature COUNT from E12 full v4; mask-aware aggregation.
                         NOT the Fed-FeRe adaptive-threshold algorithm.

Alpha is fixed by explicit CLI or calibrated via TRAIN-trained full-feature
warm-up scored on client-local SELECTION partitions. Threshold feedback also
uses SELECTION only, never certification, global reporting validation, or TEST.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
CORE = PROJECT/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
BASELINE = PROJECT/'FedFeRe_Comparison_Trial'
if not (CORE/'dmsfa_core.py').is_file() or not (BASELINE/'run_fedfere_budget_trial.py').is_file():
    raise SystemExit('Missing DMSFA v4 core or prior FedFeRe-style script; install from existing source tree')
sys.path.insert(0,str(CORE))
sys.path.insert(0,str(BASELINE))

import numpy as np
import pandas as pd
import torch
from dmsfa_core import (IDSMLP,read_data,seed_all,resource_state,risk_state,feature_costs,
                        capacity_budget,quality_requirement,train_subset,evaluate,
                        mask_aware_aggregate,fedavg)
from run_dmsfa_fl import prepare_disjoint_validation
from run_fedfere_budget_trial import aggregate_client_scores,threshold_mask,next_theta

MODES=('native_threshold','global_budget_cap','chi2_count_matched')
WEIGHTS={'cpu':.35,'memory':.25,'energy':.20,'bandwidth':.20}


def rank_by_score(scores):
    return np.argsort(-np.asarray(scores,dtype=float),kind='stable')


def clip_mask_to_budget(mask,scores,costs,budget,min_features):
    """Keep highest-ranked threshold-selected columns under a hard cost cap.

    If fewer than min_features survive, add highest-ranked unselected columns
    when budget allows. For current default per-feature cost=1, this is the
    canonical cardinality cap. No certification signal is used.
    """
    mask=np.asarray(mask,dtype=bool)
    costs=np.asarray(costs,dtype=float)
    if len(mask)!=len(costs):raise ValueError('mask/cost length mismatch')
    ranked=rank_by_score(scores)
    chosen=np.zeros(len(mask),dtype=bool)
    cost=0.
    for j in ranked:
        if mask[j] and cost+costs[j]<=budget+1e-8:
            chosen[j]=True;cost+=costs[j]
    if chosen.sum()<min_features:
        for j in ranked:
            if not chosen[j] and cost+costs[j]<=budget+1e-8:
                chosen[j]=True;cost+=costs[j]
                if chosen.sum()>=min_features:break
    if chosen.sum()<min_features:raise ValueError('No feasible common mask at requested minimum features')
    if cost>budget+1e-7:raise AssertionError('Selected features violate budget')
    return chosen


def top_count_mask(scores,k):
    n=len(scores)
    if not 1<=k<=n:raise ValueError(f'Invalid feature count {k} for {n}')
    mask=np.zeros(n,dtype=bool);mask[rank_by_score(scores)[:k]]=True
    return mask


def resource_budget(cid,rnd,args):
    return capacity_budget(resource_state(cid,rnd),WEIGHTS,args.max_features)


def reference_data(args,features):
    """Load E12 counts only, never E12 model weights or certification data for selection."""
    run=Path(args.reference_root)/f'seed{args.seed}_{args.rounds}r_{args.epochs}e_{args.loss}_cand{args.reference_candidates}'/'full'
    if not (run/'RUN_COMPLETE.txt').is_file():
        raise FileNotFoundError(f'Missing COMPLETE E12 full-v4 reference: {run}')
    m=json.loads((run/'manifest.json').read_text())
    cfg=m.get('config',{})
    must={'seed':args.seed,'rounds':args.rounds,'epochs':args.epochs,
          'loss':args.loss,'batch_size':args.batch_size,
          'learning_rate':args.learning_rate,'cert_fraction':args.cert_fraction}
    for key,val in must.items():
        if cfg.get(key)!=val:
            raise ValueError(f'E12 reference mismatch for {key}: {cfg.get(key)!r} vs {val!r}')
    if cfg.get('max_clients') is not None:
        raise ValueError('E12 reference is not a full 10-client run')
    if cfg.get('max_features')!=args.max_features:
        raise ValueError('E12 reference max_features differs')
    if m.get('features')!=features:
        raise ValueError('E12 reference feature names/order differ')
    # The DMSFA v4 count is derived using its selection validation, which may
    # advantage this control. No mask identities or certification scores leak.
    hist=json.loads((run/'mask_history.json').read_text())
    out={}
    for row in hist:
        key=(int(row['round']),int(row['client']))
        if key in out:raise ValueError('Duplicate E12 reference mask')
        out[key]=len(row['features'])
    if len(out)!=args.rounds*args.max_clients_effective:
        raise ValueError('Missing E12 full-v4 mask counts')
    summary=json.loads((run/'summary.json').read_text())
    return out,run,summary


def warmup_alpha(initial,clients,classes,dev,args):
    acc=[];weights=[]
    for cid,c in enumerate(clients):
        seed=args.seed*100000+99000+cid
        full=np.ones(initial['fc1.weight'].shape[1],dtype=bool)
        new,_=train_subset(initial,c['X_train'],c['y_train'],full,classes,dev,
                           args.epochs,args.batch_size,args.learning_rate,args.loss,seed)
        metrics=evaluate(new,c['X_select'],c['y_select'],full,classes,dev)
        acc.append(metrics['accuracy']);weights.append(len(c['y_train']))
    return float(np.clip(np.average(acc,weights=weights)+args.kappa,0.,1.)),float(np.average(acc,weights=weights))


def process(args):
    if args.seed<0 or args.rounds<1 or args.epochs<1 or args.batch_size<1:
        raise ValueError('Invalid run dimensions')
    if args.alpha is not None and not 0<=args.alpha<=1:raise ValueError('alpha must be [0,1]')
    if not (0<=args.threshold_quantile<=1 and args.threshold_eta>=0):
        raise ValueError('Invalid threshold settings')
    if not (0<args.cert_fraction<1):raise ValueError('cert_fraction must be (0,1)')
    if args.min_features<1 or args.max_features<args.min_features:raise ValueError('Invalid feature bounds')
    torch.set_num_threads(args.torch_threads)
    seed_all(args.seed)
    if args.device=='mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS explicitly requested but not available')
    device=torch.device('mps' if args.device in ('auto','mps') and torch.backends.mps.is_available() else 'cpu')
    root=Path(args.output_root)
    out=root/f'seed{args.seed}_{args.rounds}r_{args.epochs}e_{args.loss}'/args.mode
    if (out/'RUN_COMPLETE.txt').is_file():
        if args.resume:
            print(f'SKIP completed: {out}',flush=True);return
        raise FileExistsError(f'Run already completed: {out}')
    if out.exists():raise FileExistsError(f'Existing partial directory; not overwriting: {out}')
    # Do not construct an output or load test.csv until known policy args validate.
    if args.max_clients is not None and args.mode=='chi2_count_matched':
        raise ValueError('Feature-count reference mode requires full client set')
    t0=time.perf_counter()
    features,enc,clients,Xglobal,yglobal,_=read_data(args.data_dir,args.seed,val_fraction=.20,limit_clients=args.max_clients)
    prepare_disjoint_validation(clients,args.seed,args.cert_fraction)
    d=len(features);classes=len(enc.classes_)
    if args.max_features>d:raise ValueError('max_features exceeds dataset dimensions')
    args.max_clients_effective=len(clients)
    costs=feature_costs(features)
    t_chi=time.perf_counter()
    importance, local_scores, score_weights=aggregate_client_scores(clients)
    chi_seconds=time.perf_counter()-t_chi
    ranked=rank_by_score(importance)
    if not np.all(np.isfinite(importance)):raise AssertionError('Invalid chi2 scores')
    # E12 constructs its initial MLP with seed initialized before read_data.
    # Both data splitting and chi2 scoring use local deterministic generators.
    seed_all(args.seed)
    model=IDSMLP(d,classes).to(device)
    initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    del model
    reference_counts=None;reference_dir=None;reference_summary=None
    if args.mode=='chi2_count_matched' or args.with_reference:
        reference_counts,reference_dir,reference_summary=reference_data(args,features)
    if args.alpha is not None:
        alpha=float(args.alpha);warmup_acc=None;alpha_prov='explicit fixed alpha'
    else:
        alpha,warmup_acc=warmup_alpha(initial,clients,classes,device,args)
        alpha_prov='full-feature TRAIN warmup evaluated on local SELECTION subsets; plus kappa'
    theta=float(np.quantile(importance,args.threshold_quantile))
    # Prepare outputs after all prerequisites are validated.
    out.mkdir(parents=True,exist_ok=False)
    (out/'RUN_INCOMPLETE.txt').write_text('Incomplete; do not report as result.\n')
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
       'mode':args.mode,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       'config':{k:v for k,v in vars(args).items() if isinstance(v,(str,int,float,bool,type(None)))},
       'source':'Existing FedFeRe_Comparison_Trial/run_fedfere_budget_trial.py chi2 and Eq9-style theta helpers',
       'model':'IDSMLP [39,64,32,34], exact E12 v4 backbone, loss and local optimizer',
       'data':'CICIoT2023, same client TRAIN/selection/certification split as E12; TEST never loaded',
       'selection_score_data':'client TRAIN-only chi2. Theta feedback and alpha calibration use client-local selection only',
       'certification':'post local-training, BEFORE aggregation, independent client-local certification with fixed global class inventory',
       'global_reporting':'global validation data used for reporting only; NEVER selector feedback',
       'chi2_details':'client-local min-max, max-normalized scores, sample-weighted global average (adaptation)',
       'alpha':alpha,'alpha_source':alpha_prov,'warmup_selection_accuracy':warmup_acc,
       'reference_dir':str(reference_dir) if reference_dir else None,
       'research_limitations':[
         'NOT original Fed-FeRe paper reproduction: no faithful GRU temporal sequences, changed dataset and client count',
         'Common-mask global cap is an added heterogeneous resource constraint absent from original baseline',
         'Count-matched mode is a chi2 feature-ranking control, NOT Fed-FeRe adaptive threshold',
         'No paper-faithful alpha weighting/initialization independently verified',
         'Different selected feature counts imply performance comparison is not purely selector-only except count-matched mode',
         'All budgets are simulated, not physical IoT resources',
         'No TEST, no real transport, no real power measurement',
         'This reference is selected from prior data; reuse with independent TEST only under a frozen protocol']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(f'FedFeRe-style SAME PROTOCOL: {args.mode} seed={args.seed}, {args.rounds}r x {args.epochs}e, device={device}',flush=True)
    print(f'Alpha={alpha:.6f} ({alpha_prov}); theta0={theta:.6f}; chi2_seconds={chi_seconds:.3f}',flush=True)
    state=copy.deepcopy(initial)
    all_rows=[];round_rows=[];maskhist=[];prior_acc=None
    for rnd in range(args.rounds):
        if rnd and args.mode!='chi2_count_matched':
            theta=next_theta(theta,prior_acc,alpha,args.threshold_eta)
        base_mask=threshold_mask(importance,theta,args.min_features)
        budgets=[resource_budget(cid,rnd,args) for cid in range(len(clients))]
        min_budget=min(budgets)
        if args.mode=='global_budget_cap':
            common_mask=clip_mask_to_budget(base_mask,importance,costs,min_budget,args.min_features)
            masks=[common_mask.copy() for _ in clients]
        elif args.mode=='native_threshold':
            masks=[base_mask.copy() for _ in clients]
        else:
            masks=[top_count_mask(importance,reference_counts[(rnd+1,cid)]) for cid in range(len(clients))]
        states=[];weights=[];acc=[]
        for cid,(c,mask,budget) in enumerate(zip(clients,masks,budgets)):
            cost=float(costs[mask].sum())
            if args.mode!='native_threshold' and cost>budget+1e-7:
                raise AssertionError(f'{args.mode} violates resource budget client {cid} round {rnd+1}')
            local_seed=args.seed*100000+rnd*100+cid
            new,seconds=train_subset(state,c['X_train'],c['y_train'],mask,classes,device,
                                     args.epochs,args.batch_size,args.learning_rate,args.loss,local_seed)
            certify=evaluate(new,c['X_cert'],c['y_cert'],mask,classes,device)
            select=evaluate(new,c['X_select'],c['y_select'],mask,classes,device)
            acc.append(select['accuracy'])
            states.append(new);weights.append(len(c['y_train']))
            actual_risk=risk_state(cid,rnd)
            target=quality_requirement(actual_risk,args.quality_min,args.quality_max)
            row={'mode':args.mode,'seed':args.seed,'round':rnd+1,'client':cid,
                 'selected_features':int(mask.sum()),'selected_cost':cost,'resource_budget':budget,
                 'original_resource_violation':int(cost>budget+1e-7),
                 'certification_macro_f1':certify['macro_f1'],
                 'certification_accuracy':certify['accuracy'],
                 'selection_accuracy_for_theta':select['accuracy'],
                 'selection_macro_f1':select['macro_f1'],
                 'absolute_quality_target':target,
                 'absolute_quality_met':int(certify['macro_f1']>=target),
                 'training_seconds':seconds,
                 'theta':theta,'alpha':alpha,'selected_feature_indices':json.dumps(np.flatnonzero(mask).tolist())}
            all_rows.append(row)
            maskhist.append({'round':rnd+1,'client':cid,'features':[features[j] for j in np.flatnonzero(mask)]})
        # Feedback uses ONLY selection partitions; never certificate or global-report validation.
        prior_acc=float(np.average(acc,weights=weights))
        state=(mask_aware_aggregate(states,weights,masks,state) if args.mode=='chi2_count_matched'
               else fedavg(states,weights))
        union=np.logical_or.reduce(masks)
        global_metrics=evaluate(state,Xglobal,yglobal,union,classes,device)
        active=all_rows[-len(clients):]
        r={'mode':args.mode,'seed':args.seed,'round':rnd+1,
           'mean_independent_local_certification_macro_f1':float(np.mean([x['certification_macro_f1'] for x in active])),
           'worst_client_certification_macro_f1':float(min(x['certification_macro_f1'] for x in active)),
           'global_union_macro_f1':float(global_metrics['macro_f1']),
           'mean_client_features':float(np.mean([x['selected_features'] for x in active])),
           'union_features':int(union.sum()),
           'original_resource_violations':int(sum(x['original_resource_violation'] for x in active)),
           'original_quality_successes':int(sum(x['absolute_quality_met'] for x in active)),
           'feedback_selection_accuracy':prior_acc,
           'theta':theta,'alpha':alpha}
        round_rows.append(r)
        pd.DataFrame(all_rows).to_csv(out/'client_round_metrics.csv',index=False)
        pd.DataFrame(round_rows).to_csv(out/'round_metrics.csv',index=False)
        (out/'mask_history.json').write_text(json.dumps(maskhist,indent=2))
        print(f' round {rnd+1}/{args.rounds}: local-cert F1={r["mean_independent_local_certification_macro_f1"]:.5f} '
              f'worst={r["worst_client_certification_macro_f1"]:.5f} global={r["global_union_macro_f1"]:.5f} '
              f'features={r["mean_client_features"]:.1f} violations={r["original_resource_violations"]} '
              f'abs_met={r["original_quality_successes"]}/{len(clients)}',flush=True)
    torch.save(state,out/'final_model.pt')
    final=round_rows[-1]
    summary={**final,'client_rounds':len(clients)*args.rounds,
             'all_round_resource_violations':int(sum(x['original_resource_violations'] for x in round_rows)),
             'all_round_quality_successes':int(sum(x['original_quality_successes'] for x in round_rows)),
             'method_wall_seconds':time.perf_counter()-t0,
             'chi2_selection_seconds':chi_seconds,'alpha_warmup_calibration_accuracy':warmup_acc,
             'reference_v4_cert_macro_f1':(reference_summary['mean_independent_local_certification_macro_f1']
                                         if reference_summary is not None else None),
             'reference_v4_mean_features':(reference_summary['mean_client_features']
                                           if reference_summary is not None else None),
             'status':'complete_validation_only','label':'FedFeRe-style adapted MLP' if args.mode!='chi2_count_matched'
                                                 else 'chi2 count-matched feature-ranking control (NOT Fed-FeRe)'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    (out/'RUN_INCOMPLETE.txt').unlink()
    (out/'RUN_COMPLETE.txt').write_text('Complete: TRAIN/selection/certification only. Held-out TEST untouched.\n')
    print(f'DONE: {args.mode} local-cert={final["mean_independent_local_certification_macro_f1"]:.5f}; '
          f'budget violations={summary["all_round_resource_violations"]}; saved={out}',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--mode',choices=MODES,required=True)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--rounds',type=int,default=5)
    ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--batch-size',type=int,default=64)
    ap.add_argument('--learning-rate',type=float,default=.001)
    ap.add_argument('--loss',choices=('balanced','standard'),default='balanced')
    ap.add_argument('--min-features',type=int,default=6)
    ap.add_argument('--max-features',type=int,default=39)
    ap.add_argument('--quality-min',type=float,default=.5)
    ap.add_argument('--quality-max',type=float,default=.7)
    ap.add_argument('--cert-fraction',type=float,default=.5)
    ap.add_argument('--threshold-quantile',type=float,default=.70)
    ap.add_argument('--threshold-eta',type=float,default=.001)
    ap.add_argument('--alpha',type=float,default=None,help='If omitted, calibrate on TRAIN-warmup + SELECTION only')
    ap.add_argument('--kappa',type=float,default=.007)
    ap.add_argument('--device',choices=('auto','cpu','mps'),default='auto')
    ap.add_argument('--torch-threads',type=int,default=2)
    ap.add_argument('--data-dir',default=str(PROJECT/'data/processed'))
    ap.add_argument('--max-clients',type=int,default=None,help='SMOKE ONLY; not publication comparison')
    ap.add_argument('--output-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_02/Results/FedFeRe_SameProtocol_MLP'))
    ap.add_argument('--reference-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_12/Results/ControlledAblation_v4'))
    ap.add_argument('--reference-candidates',type=int,default=12)
    ap.add_argument('--with-reference',action='store_true',help='Audit E12 v4 run when available')
    ap.add_argument('--resume',action='store_true',help='Skip only complete runs; refuse partial output')
    args=ap.parse_args()
    process(args)

if __name__=='__main__':main()
