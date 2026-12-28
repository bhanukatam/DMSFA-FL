#!/usr/bin/env python3
"""Controlled v4-quality-first component ablation on CICIoT2023 TRAIN/validation.

Six arms: full, no_resource, no_risk, no_dynamic, no_mask_aware, no_cost_preference.
NOT original Eq18 certified minimum-sufficient ablation. No held-out TEST access.
Requires installed DMSFA_FL_Main_v4_ResourceFair from previous package.

Deliberate controls: identical model initialization, splits, optimizer/loss, local
training seeds, disjoint selection/certification, and candidate search budget.
Each arm runs in an independent process and directory; --resume skips only
completed arms and refuses partial runs rather than silently overwriting them.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, os, sys, time
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
CORE_DIR = PROJECT / 'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
if not (CORE_DIR/'run_dmsfa_fl.py').exists():
    raise SystemExit('Missing original v4 resource-fair code. Extract DMSFA_E2_ResourceMatched_RF_Comparison.zip first.')
sys.path.insert(0,str(CORE_DIR))

import numpy as np
import pandas as pd
import torch

from dmsfa_core import (IDSMLP, read_data, seed_all, resource_state, risk_state,
    feature_costs, capacity_budget, quality_requirement, calc_local_mi,
    feature_rank, train_subset, evaluate, mask_aware_aggregate, fedavg)
from quality_first_formulation import select_quality_first_retrained
from soft_formulation import relative_target
from run_dmsfa_fl import prepare_disjoint_validation

VARIANTS = ('full','no_resource','no_risk','no_dynamic','no_mask_aware','no_cost_preference')
WEIGHTS = {'cpu': .35, 'memory': .25, 'energy': .20, 'bandwidth': .20}


def true_context(cid, round_index, args, costs):
    res=resource_state(cid,round_index)
    risk=risk_state(cid,round_index)
    budget=capacity_budget(res, WEIGHTS, args.max_features)
    target=quality_requirement(risk,args.quality_min,args.quality_max)
    return {'resource': res,'risk':risk,'budget':budget,'target':target}


def ablation_policy(variant, original, cid, round_index, args, costs):
    """Return selector budget/risk/target, plus baseline audit context."""
    assert variant in VARIANTS
    if variant=='no_resource':
        budget=float(costs.sum())  # no simulated resource cap; original cap audited
    elif variant=='no_dynamic':
        # Conservative static-mask design: known deterministic simulated horizon.
        # Never uses validation/certification outcomes. This is oracle horizon
        # knowledge; disclose as a favorable assumption for static variant.
        budget=min(true_context(cid,r,args,costs)['budget'] for r in range(args.rounds))
    else:
        budget=original['budget']
    risk=.5 if variant=='no_risk' else original['risk']
    target=quality_requirement(risk,args.quality_min,args.quality_max)
    return {'budget':float(budget),'risk':float(risk),'target':float(target),
            'actual_budget':original['budget'],'actual_risk':original['risk'],
            'actual_target':original['target']}


def select_and_train(variant, rnd, cid, c, state, ranking, costs, n_classes, device, args, frozen):
    original=true_context(cid,rnd,args,costs)
    ab=ablation_policy(variant,original,cid,rnd,args,costs)
    train_seed=args.seed*100000+rnd*100+cid
    # Static mask is selected only at round zero (conservative budget), then
    # trained from the current global model each round with the same optimizer.
    if variant=='no_dynamic' and cid in frozen:
        mask=frozen[cid].copy()
        update,elapsed=train_subset(state,c['X_train'],c['y_train'],mask,n_classes,device,
            args.epochs,args.batch_size,args.learning_rate,args.loss,train_seed)
        policy={'candidate_trainings':0,'selector_seconds':0.0,
                'training_seconds':float(elapsed),'status':'static_reused_mask',
                'selected_cost':float(costs[mask].sum()),'achieved_quality':None,
                'stop_reason':'frozen_from_round_1'}
    else:
        full=np.ones(len(costs),dtype=bool)
        reference,ref_seconds=train_subset(state,c['X_train'],c['y_train'],full,
            n_classes,device,args.epochs,args.batch_size,args.learning_rate,args.loss,train_seed)
        qfull=evaluate(reference,c['X_select'],c['y_select'],full,n_classes,device)['macro_f1']
        relative,_=relative_target(qfull,ab['risk'],args.soft_eps_low,args.soft_eps_high)
        ctx={'costs':costs,'rank':ranking,'budget':ab['budget'],'target':ab['target'],
             'risk':ab['risk'],'resources':original['resource'],
             'kmin':args.min_features,'kmax':args.max_features}
        def train_candidate(mask):
            st,sec=train_subset(state,c['X_train'],c['y_train'],mask,n_classes,device,
                args.epochs,args.batch_size,args.learning_rate,args.loss,train_seed)
            q=evaluate(st,c['X_select'],c['y_select'],mask,n_classes,device)['macro_f1']
            return q,st,sec
        mask,update,policy=select_quality_first_retrained(c,ctx,train_candidate,
            q_full=qfull,relative_target=relative,
            max_candidate_trainings=args.candidate_trainings,
            candidate_batch=args.candidate_batch,starting_features=args.starting_features,
            max_additions=args.max_additions,max_swaps=args.max_swaps,
            w_cost=0.0 if variant=='no_cost_preference' else args.qf_w_cost,
            w_deficit=args.qf_w_deficit)
        policy['selector_seconds']=float(policy.get('selector_seconds',0.))+ref_seconds
        policy['training_seconds']=float(policy.get('training_seconds',0.))+ref_seconds
        if mask is not None and variant=='no_dynamic':frozen[cid]=mask.copy()
    if mask is None:
        return None,None,{'client':cid,'round':rnd+1,'selection_status':policy.get('status'),
          'resource_feasible_original':False,'candidate_trainings':policy.get('candidate_trainings',0)}
    actual_cost=float(costs[mask].sum())
    certified=evaluate(update,c['X_cert'],c['y_cert'],mask,n_classes,device)
    return mask,update,dict(client=cid,round=rnd+1,
        certification_macro_f1=float(certified['macro_f1']),
        certification_accuracy=float(certified['accuracy']),
        selection_macro_f1=policy.get('achieved_quality'),
        actual_risk=float(original['risk']),selector_risk=float(ab['risk']),
        original_knowledge_quality_target=float(original['target']),
        selector_quality_target=float(ab['target']),
        original_resource_budget=float(original['budget']),
        selector_resource_budget=float(ab['budget']),
        selected_feature_cost=actual_cost,selected_features=int(mask.sum()),
        original_budget_violation=bool(actual_cost>original['budget']+1e-7),
        selector_budget_violation=bool(actual_cost>ab['budget']+1e-7),
        absolute_quality_met=bool(certified['macro_f1']>=original['target']),
        absolute_quality_deficit=max(0.,float(original['target'])-certified['macro_f1']),
        candidate_trainings=policy.get('candidate_trainings'),
        selector_seconds=policy.get('selector_seconds'),
        selection_status=policy.get('status'),
        selection_stop_reason=policy.get('stop_reason'))


def run(args):
    torch.set_num_threads(args.torch_threads)
    seed_all(args.seed)
    dev=torch.device('mps' if args.device in ('auto','mps') and torch.backends.mps.is_available() else 'cpu')
    if args.device=='mps' and dev.type!='mps':raise RuntimeError('MPS requested but unavailable')
    if not (0<args.cert_fraction<1):raise ValueError('Invalid certification fraction')
    if args.candidate_trainings<2 or args.rounds<1 or args.epochs<1 or args.starting_features<args.min_features:
        raise ValueError('Invalid run settings')
    if args.min_features>args.max_features:raise ValueError('Invalid feature bounds')
    output=Path(args.output_root)/f'seed{args.seed}_{args.rounds}r_{args.epochs}e_{args.loss}_cand{args.candidate_trainings}'/args.variant
    if (output/'RUN_COMPLETE.txt').exists():
        if args.resume:
            print(f'SKIP existing completed {args.variant}: {output}',flush=True)
            return
        raise FileExistsError(f'Completed experiment exists, refusing overwrite: {output}')
    if output.exists():raise FileExistsError(f'Existing partial or unrelated experiment; refusing overwrite: {output}')
    output.mkdir(parents=True,exist_ok=False)
    (output/'RUN_INCOMPLETE.txt').write_text('Not yet complete. Do not use in results.\n')
    names,encoder,clients,Xv,yv,_=read_data(args.data_dir,args.seed,val_fraction=.20,limit_clients=args.max_clients)
    prepare_disjoint_validation(clients,args.seed,args.cert_fraction)
    d=len(names)
    if not(1<=args.min_features<=args.max_features<=d):raise ValueError('Dataset incompatible feature bounds')
    costs=feature_costs(names)
    rankings=[feature_rank(calc_local_mi(c['X_train'],c['y_train'],args.seed+cid))
              for cid,c in enumerate(clients)]
    model=IDSMLP(d,len(encoder.classes_)).to(dev)
    initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    state=copy.deepcopy(initial)
    codehash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    config={key:val for key,val in vars(args).items() if isinstance(val,(str,int,float,bool,type(None)))}
    manifest={'time_utc':datetime.now(timezone.utc).isoformat(),
      'variant':args.variant,'code_sha256':codehash,'config':config,
      'model_architecture':[d,64,32,len(encoder.classes_)],
      'features':names,'label_names':encoder.classes_.tolist(),'clients':len(clients),
      'data':'TRAIN and validation only; TEST is not read',
      'classifier':'same full 39-input MLP with masked inputs; no sparse model',
      'split':'client-local selection and independent certification; both derived from local validation',
      'same_initializer_and_training_seed_across_variants':True,
      'protocol':'v4 quality-first ablations only; original Eq18 not fully implemented',
      'ablation_definitions':{
        'full':'unchanged v4 quality-first, hard simulated resource budget, risk-varying target, every-round reselection, mask-aware fc1 aggregation, small cost preference',
        'no_resource':'remove resource cap for selector; audit against original simulated cap and report violations',
        'no_risk':'hold selector risk fixed at 0.5 (target midpoint); audit certification vs original varying risk target',
        'no_dynamic':'choose mask in round 1 under known minimum budget over planned rounds; freeze mask thereafter; favorable deterministic-horizon oracle',
        'no_mask_aware':'replace mask-aware FC1 aggregation with standard same-dimensional dense sample-weighted FedAvg; local inputs still masked',
        'no_cost_preference':'set quality-first cost regularization weight to zero; tests cost preference, NOT full original Eq18 minimum-sufficiency module'}[args.variant],
      'missing_claims':'No physical device timing or network energy; no original Eq18 feasibility proof; no final TEST; not a Fed-FeRe reproduction'}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(f'E12 v4 ABLATION: {args.variant} | seed={args.seed} rounds={args.rounds} epochs={args.epochs} clients={len(clients)} device={dev}',flush=True)
    print(f'OUTPUT: {output}',flush=True)
    rows=[];round_rows=[];maskhistory=[];frozen={};total_wall=time.perf_counter()
    for rnd in range(args.rounds):
        states=[];masks=[];weights=[]
        for cid,c in enumerate(clients):
            mask,update,log=select_and_train(args.variant,rnd,cid,c,state,rankings[cid],costs,
                 len(encoder.classes_),dev,args,frozen)
            log['variant']=args.variant
            rows.append(log)
            if mask is None:continue
            masks.append(mask);states.append(update);weights.append(len(c['y_train']))
            maskhistory.append({'variant':args.variant,'round':rnd+1,'client':cid,
                                'features':[names[j] for j in np.flatnonzero(mask)]})
        if not states:raise RuntimeError(f'Round {rnd+1}: all clients infeasible')
        state=(fedavg(states,weights) if args.variant=='no_mask_aware' else
               mask_aware_aggregate(states,weights,masks,state))
        union=np.logical_or.reduce(masks)
        union_f1=evaluate(state,Xv,yv,union,len(encoder.classes_),dev)['macro_f1']
        active=[r for r in rows if r['round']==rnd+1 and 'certification_macro_f1' in r]
        round_record={'variant':args.variant,'seed':args.seed,'round':rnd+1,
           'global_union_macro_f1':union_f1,
           'mean_independent_local_certification_macro_f1':float(np.mean([r['certification_macro_f1'] for r in active])),
           'worst_client_certification_macro_f1':float(np.min([r['certification_macro_f1'] for r in active])),
           'mean_client_features':float(np.mean([r['selected_features'] for r in active])),
           'union_features':int(union.sum()),
           'original_resource_violations':sum(r['original_budget_violation'] for r in active),
           'original_quality_successes':sum(r['absolute_quality_met'] for r in active),
           'mean_original_quality_deficit':float(np.mean([r['absolute_quality_deficit'] for r in active])),
           'active_clients':len(active),
           'mean_selection_time_seconds':float(np.mean([r['selector_seconds'] or 0 for r in active]))}
        round_rows.append(round_record)
        pd.DataFrame(rows).to_csv(output/'client_round_metrics.csv',index=False)
        pd.DataFrame(round_rows).to_csv(output/'round_metrics.csv',index=False)
        (output/'mask_history.json').write_text(json.dumps(maskhistory,indent=2))
        print(f"  round {rnd+1}/{args.rounds}: cert F1={round_record['mean_independent_local_certification_macro_f1']:.5f} worst={round_record['worst_client_certification_macro_f1']:.5f} union F1={union_f1:.5f} features={round_record['mean_client_features']:.1f} violations={round_record['original_resource_violations']} abs_met={round_record['original_quality_successes']}/{len(active)}",flush=True)
    torch.save(state,output/'final_model.pt')
    summary={**round_rows[-1], 'method_wall_seconds':time.perf_counter()-total_wall,
        'all_round_resource_violations':int(sum(x['original_resource_violations'] for x in round_rows)),
        'all_round_quality_successes':int(sum(x['original_quality_successes'] for x in round_rows)),
        'quality_target_type':'original risk-dependent Eq18 target, evaluated (not guaranteed)',
        'complete':True}
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    (output/'RUN_INCOMPLETE.txt').unlink()
    (output/'RUN_COMPLETE.txt').write_text('Completed validation-only v4 ablation. TEST untouched.\n')
    print(f"DONE {args.variant}: certification={summary['mean_independent_local_certification_macro_f1']:.5f}; elapsed={summary['method_wall_seconds']:.1f}s",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--variant',required=True,choices=VARIANTS)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--rounds',type=int,default=2)
    ap.add_argument('--epochs',type=int,default=2)
    ap.add_argument('--candidate-trainings',type=int,default=6)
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
    ap.add_argument('--data-dir',default=str(PROJECT/'data/processed'))
    ap.add_argument('--output-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_12/Results/ControlledAblation_v4'))
    ap.add_argument('--device',choices=['auto','mps','cpu'],default='auto')
    ap.add_argument('--torch-threads',type=int,default=2)
    ap.add_argument('--max-clients',type=int,default=None,help='SMOKE ONLY (not official E12)')
    ap.add_argument('--resume',action='store_true',help='Skip completed runs; never overwrite partial runs')
    args=ap.parse_args()
    run(args)

if __name__=='__main__':main()
