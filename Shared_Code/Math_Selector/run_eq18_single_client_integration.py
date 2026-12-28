#!/usr/bin/env python3
"""Validation-only, single-client, one-round integration of Eq18 prototype with v4.

Research smoke test, NOT a full federated benchmark or proof of global Eq18 optimum.
Preserves original v4/E1-E12 scripts/results. No held-out TEST access.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch

PROJECT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
CORE=PROJECT/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
if not (CORE/'dmsfa_core.py').is_file():
    raise SystemExit('Missing v4 dmsfa_core.py at '+str(CORE))
sys.path.insert(0,str(CORE))
sys.path.insert(0,str(CODE))
from dmsfa_core import (IDSMLP, seed_all, read_data, resource_state, risk_state,
    feature_costs, capacity_budget, quality_requirement, calc_local_mi, feature_rank,
    train_subset, evaluate, mask_aware_aggregate)
from run_dmsfa_fl import prepare_disjoint_validation
from eq18_constrained_selector_v1 import select_eq18_bounded_retrained,certify_once

WEIGHTS={'cpu':.35,'memory':.25,'energy':.20,'bandwidth':.20}

def sha256(p):
    p=Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None

def prepare(args):
    if not (0<args.cert_fraction<1 and 1<=args.min_features<=args.max_features
            and args.candidate_trainings>=1 and args.epochs>=1 and args.round_index>=0):
        raise ValueError('Bad training, selector or certification parameters')
    if not args.client_id>=0:raise ValueError('Invalid client index')
    if not 0<=args.quality_min<=args.quality_max<=1:raise ValueError('Bad quality policy')
    device=torch.device('mps' if args.device in ('auto','mps') and torch.backends.mps.is_available() else 'cpu')
    if args.device=='mps' and device.type!='mps':raise RuntimeError('MPS unavailable')
    torch.set_num_threads(args.torch_threads)
    seed_all(args.seed)
    # Never set limit_clients=1 here. E12 trains a scaler on ALL ten clients' TRAIN
    # portions; selecting only client 0 before the fit would change preprocessing.
    names,encoder,clients,_xglobal,_yglobal,_scaler=read_data(
        args.data_dir,args.seed,val_fraction=.20,limit_clients=None)
    del _xglobal,_yglobal,_scaler
    if args.client_id>=len(clients):raise ValueError('Client index exceeds dataset clients')
    prepare_disjoint_validation(clients,args.seed,args.cert_fraction)
    d=len(names);classes=len(encoder.classes_)
    if args.max_features>d:raise ValueError(f'max-features={args.max_features} > dataset d={d}')
    client=clients[args.client_id]
    costs=feature_costs(names)
    ranking=feature_rank(calc_local_mi(client['X_train'],client['y_train'],args.seed+args.client_id))
    resources=resource_state(args.client_id,args.round_index)
    risk=risk_state(args.client_id,args.round_index)
    budget=capacity_budget(resources,WEIGHTS,args.max_features)
    target=quality_requirement(risk,args.quality_min,args.quality_max)
    if args.state_source=='fresh':
        model=IDSMLP(d,classes).to(device)
        state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        source_file=None
    else:
        source_file=PROJECT/'DMSFA_Experiments/Experiment_12/Results/ControlledAblation_v4'/f'seed{args.seed}_5r_3e_balanced_cand12/full/final_model.pt'
        if not source_file.is_file():raise FileNotFoundError('E12 v4 checkpoint missing: '+str(source_file))
        state=torch.load(source_file,map_location='cpu',weights_only=True)
        template=IDSMLP(d,classes).state_dict()
        if set(state)!=set(template) or any(state[k].shape!=template[k].shape for k in template):
            raise ValueError('E12 checkpoint model shape incompatible')
        state={k:v.detach().cpu().clone() for k,v in state.items()}
    return names,encoder,clients,client,device,costs,ranking,resources,risk,budget,target,state,source_file

def main(args):
    out=Path(args.output_root)/f'seed{args.seed}_client{args.client_id}_round{args.round_index+1}_{args.state_source}_{args.epochs}e_cand{args.candidate_trainings}'
    if (out/'RUN_COMPLETE.txt').is_file():
        if args.resume:
            print('SKIP Eq18 completed:',out,flush=True)
            return
        raise FileExistsError(f'Completed output exists: {out}')
    if out.exists():raise FileExistsError(f'Existing incomplete output; refusing overwrite: {out}')
    names,encoder,clients,client,device,costs,rank,resources,risk,budget,target,state,source_file=prepare(args)
    d=len(names);classes=len(encoder.classes_)
    t0=time.perf_counter()
    frozen_state={k:v.detach().cpu().clone() for k,v in state.items()}
    base_seed=args.seed*100000+args.round_index*100+args.client_id
    print(f'Eq18 ONE-CLIENT INTEGRATION seed={args.seed} cid={args.client_id}, '
          f'd={d}, classes={classes}, device={device}, source={args.state_source}',flush=True)
    print(f'Risk={risk:.3f} required quality={target:.5f} modeled budget={budget:.3f}, '
          f'K=[{args.min_features},{args.max_features}], TRAIN+selection/cert only, TEST untouched',flush=True)
    full_mask=np.ones(d,dtype=bool)
    reference_q=None;reference_secs=0.
    if args.full_reference:
        ref,reference_secs=train_subset(state,client['X_train'],client['y_train'],
           full_mask,classes,device,args.epochs,args.batch_size,args.learning_rate,args.loss,base_seed)
        reference_q=float(evaluate(ref,client['X_select'],client['y_select'],full_mask,classes,device)['macro_f1'])
        print(f'Full-{d} reference SELECTION F1={reference_q:.5f}; '
              f'full cost={costs.sum():.2f}; resource feasible={bool(costs.sum()<=budget+1e-8)}',flush=True)
    ctx={'costs':costs,'rank':rank,'budget':budget,'target':target,'risk':risk,
         'resources':resources,'kmin':args.min_features,'kmax':args.max_features}
    seen=set()
    def trainer(mask):
        key=tuple(np.flatnonzero(mask).tolist())
        if key in seen:raise AssertionError('Duplicate trained candidate')
        seen.add(key)
        trained,sec=train_subset(state,client['X_train'],client['y_train'],mask,classes,device,
                                args.epochs,args.batch_size,args.learning_rate,args.loss,base_seed)
        score=evaluate(trained,client['X_select'],client['y_select'],mask,classes,device)['macro_f1']
        return float(score),trained,float(sec)
    mask,update,policy=select_eq18_bounded_retrained(client,ctx,trainer,
          q_full=reference_q,max_candidate_trainings=args.candidate_trainings,
          candidate_batch=args.candidate_batch,starting_features=args.starting_features,
          max_additions=args.max_additions,max_swaps=args.max_swaps)
    # One-and-only-once certification, only for selection-quality-sufficient masks.
    cert_calls=[0]
    def certifier(candidate_mask,candidate_state):
        cert_calls[0]+=1
        return float(evaluate(candidate_state,client['X_cert'],client['y_cert'],
                              candidate_mask,classes,device)['macro_f1'])
    accepted_mask,accepted_state,final=certify_once(mask,update,policy,certifier)
    if cert_calls[0] != int(mask is not None):
        raise AssertionError('Certification must be invoked exactly once for a candidate, never for failed search')
    if accepted_mask is None:
        aggregation='global_unchanged_skip_update';updated_global=state
    else:
        if not (final['certification_quality_met'] and final['quality_met']):raise AssertionError('Invalid update gate')
        if sum(costs[accepted_mask])>budget+1e-8:raise AssertionError('Budget violated by accepted update')
        updated_global=mask_aware_aggregate([accepted_state],[len(client['y_train'])],[accepted_mask],state)
        aggregation='single_client_mask_aware_aggregation'
    # Ensure no accidental in-place mutation of the frozen global state
    if any(not torch.equal(v,frozen_state[k]) for k,v in state.items()):
        raise AssertionError('Frozen initial state modified in place')
    # Verify skip update has exact same state; no post-certification retuning.
    if accepted_mask is None and any(not torch.equal(updated_global[k],state[k]) for k in state):
        raise AssertionError('Skipped client changed global model')
    if accepted_mask is not None:
        for j in np.flatnonzero(~accepted_mask):
            if not torch.equal(updated_global['fc1.weight'][:,j],state['fc1.weight'][:,j]):
                raise AssertionError('Unselected global FC1 column modified')
    t=time.perf_counter()-t0
    summary={'title':'Single-client one-round Eq18 constrained-selector INTEGRATION DIAGNOSTIC',
        'data_scope':'TRAIN + local SELECTION/CERTIFICATION ONLY; TEST not opened',
        'non_claims':['NOT completed federated benchmark','NOT global optimality proof for d=39',
           'NOT full Fig1 scientific validation','NOT hardware resource evidence'],
        'seed':args.seed,'client_id':args.client_id,'round':args.round_index+1,
        'device':str(device),'state_source':args.state_source,
        'source_checkpoint':str(source_file) if source_file else None,
        'source_checkpoint_sha256':sha256(source_file) if source_file else None,
        'features_total':d,'classes_total':classes,
        'train_rows':len(client['y_train']),'selection_rows':len(client['y_select']),
        'certification_rows':len(client['y_cert']),
        'risk':float(risk),'required_quality':float(target),'resources':resources,
        'modeled_budget':float(budget),'full_feature_cost':float(costs.sum()),
        'full_feature_selection_f1_diagnostic':reference_q,
        'full_reference_training_seconds':float(reference_secs),
        'candidate_masks_trained':len(seen),'selection_status':final['status'],
        'certification_status':final.get('certification_status'),
        'selection_quality':final.get('achieved_quality'),
        'best_diagnostic_quality':final.get('best_diagnostic_quality'),
        'certification_quality':final.get('certification_quality'),
        'selected_feature_indices':np.flatnonzero(mask).tolist() if mask is not None else [],
        'accepted_feature_indices':np.flatnonzero(accepted_mask).tolist() if accepted_mask is not None else [],
        'certification_calls':cert_calls[0],
        'resource_feasible_selection':final.get('resource_feasible'),
        'selected_cost':final.get('selected_cost'),
        'quality_met_on_selection':bool(final.get('quality_met')),
        'quality_met_on_certification':bool(final.get('certification_quality_met')),
        'skip_update':accepted_mask is None,'global_update_action':aggregation,
        'candidate_trainings':final['candidate_trainings'],'bounded_search':not final.get('searched_all_cardinality_subsets',False),
        'globally_optimal':bool(final.get('globally_optimal',False)),
        'infeasible_proven_for_fixed_evaluation':bool(final.get('infeasible_proven_for_fixed_evaluation',False)),
        'elapsed_seconds':float(t),
        'code_sha256':{'pilot':sha256(Path(__file__)),'selector':sha256(CODE/'eq18_constrained_selector_v1.py'),
          'v4_core':sha256(CORE/'dmsfa_core.py'),'v4_runner':sha256(CORE/'run_dmsfa_fl.py')},
        'args':{k:v for k,v in vars(args).items() if isinstance(v,(str,int,float,bool,type(None)))}}
    out.mkdir(parents=True,exist_ok=False)
    (out/'RUN_INCOMPLETE.txt').write_text('Incomplete; not citable\n')
    (out/'EQ18_SINGLE_CLIENT_SUMMARY.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    report=(f"# Eq. 18 constrained selector — one-client/one-round integration (VALIDATION ONLY)\n\n"
      f"**Not** a completed federated trial or minimum-sufficiency proof.\n\n"
      f"- Seed: {args.seed}; client: {args.client_id}; class count: {classes}; features: {d}; device: {device}.\n"
      f"- Initial model: {args.state_source}; risk: {risk:.3f}; required Macro-F1: **{target:.5f}**; modeled budget: **{budget:.3f}**.\n"
      f"- TRAIN/SELECTION/CERT samples: {len(client['y_train'])}/{len(client['y_select'])}/{len(client['y_cert'])}. No held-out TEST access.\n"
      f"- Candidate trainings: {len(seen)} (cap {args.candidate_trainings}); search: {final.get('search_type')}.\n"
      f"- Full-{d} selection diagnostic: {reference_q if reference_q is not None else 'not run'}; "
      f"full feature cost: {costs.sum():.2f} (not necessarily budget feasible).\n"
      f"- Selection status: **{final['status']}**; best diagnostic selection Macro-F1: {final.get('best_diagnostic_quality')}.\n"
      f"- Certified status: **{final.get('certification_status')}**; certification F1: {final.get('certification_quality')}.\n"
      f"- Global action: **{aggregation}**. Rejected updates never change the global state.\n"
      f"- Selector is bounded and does not prove infeasibility if no sufficient mask is found.\n"
      f"- Client risk and resource inputs are simulated proxies, not sensed physical budgets.\n"
      f"- Cost per feature is default 1.0 proxy unless local v4 code provides calibrated costs.\n"
      f"- No result here supports final TEST performance or ≥10% Fed-FeRe advantage.\n")
    (out/'EQ18_SINGLE_CLIENT_REPORT.md').write_text(report)
    (out/'RUN_INCOMPLETE.txt').unlink()
    (out/'RUN_COMPLETE.txt').write_text('Complete single-client integration; validation only\n')
    print(f"Eq18 selection={final['status']}; certification={final.get('certification_status')}; "
          f'best_selection_F1={final.get("best_diagnostic_quality")}; candidates={len(seen)}; action={aggregation}',flush=True)
    print('REPORT:',out/'EQ18_SINGLE_CLIENT_REPORT.md',flush=True)

def cli():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--client-id',type=int,default=0)
    ap.add_argument('--round-index',type=int,default=0,help='Zero-indexed; default first round')
    ap.add_argument('--state-source',choices=['fresh','e12_final'],default='fresh')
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
    ap.add_argument('--batch-size',type=int,default=64)
    ap.add_argument('--learning-rate',type=float,default=.001)
    ap.add_argument('--cert-fraction',type=float,default=.5)
    ap.add_argument('--loss',choices=['standard','balanced'],default='balanced')
    ap.add_argument('--data-dir',default=str(PROJECT/'data/processed'))
    ap.add_argument('--output-root',default=str(PROJECT/'DMSFA_Experiments/00_IEEE_Targets/Results/Eq18SingleClient_v1'))
    ap.add_argument('--device',choices=['auto','mps','cpu'],default='auto')
    ap.add_argument('--torch-threads',type=int,default=2)
    ap.add_argument('--no-full-reference',dest='full_reference',action='store_false')
    ap.add_argument('--resume',action='store_true')
    ap.set_defaults(full_reference=True)
    args=ap.parse_args();main(args)

if __name__=='__main__':cli()
