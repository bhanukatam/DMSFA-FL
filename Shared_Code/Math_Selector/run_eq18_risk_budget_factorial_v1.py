#!/usr/bin/env python3
"""2x2 frozen-checkpoint diagnostic: independently vary Eq18 risk/quality and proxy budget.

This counterfactual design holds global checkpoint, client TRAIN/splits, optimizer
seed, model, and candidate-trainer function fixed while selectively using
round 1 or round 2 policy inputs. Does NOT run sequential FL, held-out TEST,
or the original E1-E12 experiments. Offline validation/reused E12 checkpoint.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
import run_eq18_multiclient_one_round as core_client
from run_eq18_single_client_integration import prepare, sha256, WEIGHTS
from run_eq18_multiclient_one_round import digest_state

VERSION='1.0.0'
ARM_ORDER=((0,0),(1,0),(0,1),(1,1))  # (risk schedule, resource schedule)


def get_config(args):
    fields=('seed','client_ids','state_source','epochs','candidate_trainings',
            'candidate_batch','starting_features','max_additions','max_swaps',
            'min_features','max_features','quality_min','quality_max',
            'batch_size','learning_rate','cert_fraction','loss','data_dir',
            'device','torch_threads')
    return {k:getattr(args,k) for k in fields}


def schedules(cid,risk_round,budget_round,quality_min,quality_max,actual_risk,actual_resource,actual_capacity,actual_quality):
    """Independent policy knobs. Training round/seed is deliberately fixed at zero."""
    risk=float(actual_risk(cid,risk_round))
    resource=actual_resource(cid,budget_round)
    budget=float(actual_capacity(resource,WEIGHTS,39))
    target=float(actual_quality(risk,quality_min,quality_max))
    return risk,resource,budget,target


def get_args():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--client-ids',default='0,1')
    ap.add_argument('--state-source',choices=['fresh','e12_final'],default='e12_final')
    ap.add_argument('--epochs',type=int,default=2)
    ap.add_argument('--candidate-trainings',type=int,default=6)
    ap.add_argument('--candidate-batch',type=int,default=3)
    ap.add_argument('--starting-features',type=int,default=23)
    ap.add_argument('--max-additions',type=int,default=16)
    ap.add_argument('--max-swaps',type=int,default=2)
    ap.add_argument('--min-features',type=int,default=6)
    ap.add_argument('--max-features',type=int,default=39)
    ap.add_argument('--quality-min',type=float,default=.40)
    ap.add_argument('--quality-max',type=float,default=.60)
    ap.add_argument('--batch-size',type=int,default=64)
    ap.add_argument('--learning-rate',type=float,default=.001)
    ap.add_argument('--cert-fraction',type=float,default=.5)
    ap.add_argument('--loss',choices=['standard','balanced'],default='balanced')
    ap.add_argument('--data-dir',default=str(ROOT/'data/processed'))
    ap.add_argument('--output-root',default=str(ROOT/'DMSFA_Experiments/00_IEEE_Targets/Results/Eq18RiskBudgetFactorial_v1'))
    ap.add_argument('--run-name',default='seed42_clients0-1_frozen_e12_2e_cand6')
    ap.add_argument('--device',choices=['auto','mps','cpu'],default='auto')
    ap.add_argument('--torch-threads',type=int,default=2)
    ap.add_argument('--resume',action='store_true')
    return ap.parse_args()


def execute(args):
    if not re.fullmatch(r'[A-Za-z0-9_-]{3,100}',args.run_name):
        raise ValueError('Unsafe run-name')
    ids=[int(x.strip()) for x in args.client_ids.split(',')]
    if not ids or len(ids)!=len(set(ids)) or min(ids)<0 or len(ids)>10:
        raise ValueError('Select 1-10 distinct client IDs')
    if args.candidate_trainings<1 or args.epochs<1:
        raise ValueError('Invalid work cap')
    conf=get_config(args)
    dest=Path(args.output_root)/args.run_name
    done=dest/'RUN_COMPLETE.txt'
    if done.exists():
        if not args.resume:raise FileExistsError(dest)
        saved=json.loads((dest/'EQ18_FACTORIAL_SUMMARY.json').read_text())
        if saved['config']!=conf:
            raise ValueError('Resume refused: configuration changed')
        if saved.get('source_checkpoint'):
            if sha256(saved['source_checkpoint'])!=saved['source_checkpoint_sha256']:
                raise ValueError('Resume refused: source checkpoint hash changed')
        print('SKIP exact completed factorial:',dest)
        return
    if dest.exists():raise FileExistsError(f'Incomplete output exists: {dest}')
    args.round_index=0  # FIX optimizer seed and starting policy time; schedules independently patched.
    args.full_reference=False
    args.client_id=ids[0]
    names,encoder,clients,_,device,costs,_,_,_,_,_,initial,checkpoint=prepare(args)
    if max(ids)>=len(clients):raise ValueError('Client IDs out of range')
    initial={k:v.detach().cpu().clone() for k,v in initial.items()}
    start_digest=digest_state(initial)
    if len(names)!=39:raise ValueError('Pilot explicitly expects 39 inputs; refuse changed feature space')
    original_train=core_client.train_subset
    original_resource=core_client.resource_state
    original_risk=core_client.risk_state
    original_budget=core_client.capacity_budget
    original_quality=core_client.quality_requirement
    train_cache={}
    cached_calls=0
    unique_training_calls=0
    total_seconds=0.
    rows=[]
    arms=[]
    started=time.perf_counter()
    dest.mkdir(parents=True,exist_ok=False)
    (dest/'RUN_INCOMPLETE.txt').write_text('Factorial incomplete; not a citable result\n')
    print('EQ18 2x2 FROZEN GLOBAL: seed',args.seed,'clients',ids,'device',device)
    print('Same checkpoint/splits/optimizer seed; independently switch risk vs resource schedule; TEST untouched')
    try:
        for risk_round,budget_round in ARM_ORDER:
            arm=f'RISK_R{risk_round+1}_BUDGET_R{budget_round+1}'
            states=[];masks=[];weights=[]
            before_unique=unique_training_calls
            arm_rows=[]
            def risk_func(cid,ignored_round):
                return original_risk(cid,risk_round)
            def resource_func(cid,ignored_round):
                return original_resource(cid,budget_round)
            def cached_train(state,xtrain,ytrain,mask,classes_,device_,epochs,batch_size,lr,loss,seed):
                nonlocal cached_calls,unique_training_calls,total_seconds
                # All arms are identical except policy inputs; same id(xtrain) comes from the prepared clients.
                key=(id(xtrain), tuple(np.flatnonzero(mask).tolist()),seed,epochs,batch_size,lr,loss,classes_)
                if key in train_cache:
                    cached_calls+=1
                    trained,sec=train_cache[key]
                    return {k:v.detach().cpu().clone() for k,v in trained.items()},0.
                trained,seconds=original_train(state,xtrain,ytrain,mask,classes_,device_,epochs,batch_size,lr,loss,seed)
                unique_training_calls+=1
                total_seconds+=float(seconds)
                train_cache[key]=({k:v.detach().cpu().clone() for k,v in trained.items()},float(seconds))
                return trained,seconds
            with patch.object(core_client,'resource_state',resource_func),\
                 patch.object(core_client,'risk_state',risk_func),\
                 patch.object(core_client,'train_subset',cached_train):
                for cid in ids:
                    row,mask,state,weight=core_client.one_client(args,cid,clients[cid],initial,
                        len(encoder.classes_),device,costs,len(names))
                    expected_risk,res,expected_budget,expected_target=schedules(
                        cid,risk_round,budget_round,args.quality_min,args.quality_max,
                        original_risk,original_resource,original_budget,original_quality)
                    if abs(row['risk']-expected_risk)>1e-9 or abs(row['modeled_budget']-expected_budget)>1e-8 or abs(row['required_quality']-expected_target)>1e-9:
                        raise AssertionError('Risk/budget policies not isolated correctly')
                    out_row={**row,'arm':arm,'risk_schedule_round':risk_round+1,
                             'budget_schedule_round':budget_round+1,
                             'selection_quality_gap':None if row['best_diagnostic_quality'] is None else float(row['required_quality']-row['best_diagnostic_quality'])}
                    rows.append(out_row);arm_rows.append(out_row)
                    if mask is not None:
                        states.append(state);masks.append(mask);weights.append(weight)
                    print(f"{arm} client{cid}: target={row['required_quality']:.3f} budget={row['modeled_budget']:.3f} "
                          f"best={row['best_diagnostic_quality']} cert={row['certification_quality']} accepted={row['accepted']}",flush=True)
            if digest_state(initial)!=start_digest:
                raise AssertionError('Frozen source global state changed during factorial')
            if states:
                agg=core_client.mask_aware_aggregate(states,weights,masks,initial)
                union=np.any(np.stack(masks),axis=0)
                for j in np.flatnonzero(~union):
                    if not torch.equal(agg['fc1.weight'][:,j],initial['fc1.weight'][:,j]):
                        raise AssertionError('Inactive FC1 column mutated')
                agg_action='aggregate_eligible_only'
            else:
                agg={k:v.clone() for k,v in initial.items()}
                agg_action='no_eligible_clients_unchanged'
                if digest_state(agg)!=start_digest:
                    raise AssertionError('Zero client acceptance changed global')
            torch.save(agg,dest/f'{arm}_GLOBAL_STATE.pt')
            arms.append({'arm':arm,'risk_schedule_round':risk_round+1,'budget_schedule_round':budget_round+1,
                         'accepted':len(states),'rejected':len(ids)-len(states),
                         'n_candidate_evaluations':sum(r['candidate_trainings'] for r in arm_rows),
                         'new_unique_trainings':unique_training_calls-before_unique,
                         'aggregation_action':agg_action,
                         'aggregated_global_sha256':digest_state(agg)})
        if len(arms)!=4 or len(rows)!=len(ids)*4:
            raise AssertionError('Incomplete 2x2 factorial')
        result={'study':'Eq18 2x2 policy-factor isolation, single frozen global (NOT sequential FL)',
             'version':VERSION,'config':conf,'source_checkpoint':str(checkpoint) if checkpoint else None,
             'source_checkpoint_sha256':sha256(checkpoint) if checkpoint else None,
             'initial_global_sha256':start_digest,'features':len(names),'classes':len(encoder.classes_),
             'seed':args.seed,'client_ids':ids,'device':str(device),
             'risk_schedules':{'R1':0,'R2':1},'budget_schedules':{'R1':0,'R2':1},
             'optimizer_seed_round_fixed':0,
             'arms':arms,'clients':rows,
             'n_candidate_evaluations_all_arms':sum(r['candidate_trainings'] for r in rows),
             'n_unique_model_retrainings':unique_training_calls,'n_reused_candidate_trainings':cached_calls,
             'unique_training_seconds':total_seconds,'elapsed_host_seconds':time.perf_counter()-started,
             'source_code_sha256':{'factorial_runner':sha256(__file__),
                 'one_round':sha256(HERE/'run_eq18_multiclient_one_round.py'),
                 'selector':sha256(HERE/'eq18_constrained_selector_v1.py')},
             'limitations':[
                 'TRAIN/selection/certification only, held-out TEST untouched.',
                 'One frozen E12 final global model is reused in all four arms; this is not sequential FL.',
                 'Client and batch initialization seeds remain fixed at the first-round setting.',
                 'R1/R2 simulated risk and resource schedules are independently switched.',
                 'The search may choose different candidate masks across arms; cached masks have identical trained states.',
                 'Certification is reused across policy counterfactuals, so findings are diagnostic, not independent TEST.',
                 'Risk/resource schedules and unit feature costs are synthetic, not physical IoT measurements.',
                 'Six-candidate bounded search cannot prove global optimum, hard constraint feasibility, or infeasibility.',
                 'Original Eq18 manuscript targets are NOT represented when quality_min=.4 quality_max=.6.',
                 'Does not measure Fed-FeRe advantages or revised deployment performance.',
             ]}
        (dest/'EQ18_FACTORIAL_SUMMARY.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        cols=('arm','client_id','risk_schedule_round','budget_schedule_round','risk','required_quality',
              'modeled_budget','best_diagnostic_quality','selection_quality_gap','selection_status',
              'selection_quality','certification_status','certification_quality','selected_cost',
              'accepted','candidate_trainings','accepted_feature_count')
        with (dest/'EQ18_FACTORIAL_CLIENTS.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)
        lines=['# Eq.18 — isolated risk-target vs resource-budget 2×2 factorial (VALIDATION ONLY)','',
               '**One frozen checkpoint, clients and optimizer seeds for all arms. NOT sequential FL.**','',
               f'- Source: `{args.state_source}`; seed {args.seed}; clients {ids}; {len(names)} inputs, {len(encoder.classes_)} classes.',
               f'- Quality-range diagnostic: [{args.quality_min:.2f}, {args.quality_max:.2f}].',
               f'- Candidate evaluations: {result["n_candidate_evaluations_all_arms"]}; distinct actual retrainings: {unique_training_calls}; cached repeat calls: {cached_calls}.',
               f'- Source global SHA256: `{start_digest}`.', '',
               '| Arm | Accepted | R1/R2 quality schedule | R1/R2 resource schedule | Action |',
               '|---|---:|---|---|---|']
        for a in arms:
            lines.append(f'| {a["arm"]} | {a["accepted"]}/{len(ids)} | R{a["risk_schedule_round"]} | R{a["budget_schedule_round"]} | {a["aggregation_action"]} |')
        lines+=['','## Per-client independent policy outcomes','',
                '| Arm | Client | Required F1 | Budget | Best search F1 | Gap (target−best) | Certification F1 | Accepted | Cost |',
                '|---|---:|---:|---:|---:|---:|---:|---|---:|']
        fmt=lambda v: '—' if v is None else f'{v:.5f}'
        for r in rows:
            lines.append(f'| {r["arm"]} | {r["client_id"]} | {fmt(r["required_quality"])} | {fmt(r["modeled_budget"])} | '
                f'{fmt(r["best_diagnostic_quality"])} | {fmt(r["selection_quality_gap"])} | {fmt(r["certification_quality"])} | '
                f'{"yes" if r["accepted"] else "no"} | {fmt(r["selected_cost"])} |')
        lines+=['','## Interpretation safeguards','',
                '- Risk-only contrasts: hold budget schedule fixed and vary risk schedule (R1↔R2).',
                '- Budget-only contrasts: hold risk schedule fixed and vary budget schedule (R1↔R2).',
                '- Fixed frozen checkpoint and candidate-trainer seeds isolate the two policy inputs; candidate search paths can still change.',
                '- This does **not** establish which factors explain the earlier actual sequential-round outcomes, which used different global models.',
                '- Diagnostic quality range differs from original manuscript Eq18; no final TEST or original quality claim.',
                '- Bounded greedy can miss feasible subsets; not a global-minimum-cost or infeasibility proof.',
                '- E1–E12 outputs are never written; only this separate pilot folder is created.', '']
        (dest/'EQ18_FACTORIAL_REPORT.md').write_text('\n'.join(lines))
        (dest/'RUN_INCOMPLETE.txt').unlink()
        (dest/'RUN_COMPLETE.txt').write_text('Completed 2x2 frozen-checkpoint Eq18 factorial; validation only\n')
        print(f'PASS 2x2 factorial: arms=4, rows={len(rows)}, candidates={result["n_candidate_evaluations_all_arms"]}, unique_trainings={unique_training_calls}')
        print('REPORT:',dest/'EQ18_FACTORIAL_REPORT.md')
    except BaseException:
        # Keep incomplete marker to prevent false reporting; never delete or overwrite partial results.
        raise


if __name__=='__main__':
    execute(get_args())
