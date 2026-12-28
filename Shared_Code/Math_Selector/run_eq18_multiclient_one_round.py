#!/usr/bin/env python3
"""One frozen-model, multiple-client Eq18 feasible-first integration (VALIDATION ONLY).

Runs the existing bounded Eq18 selector independently on each selected client,
certifies each eligible update once, then aggregates all accepted updates ONCE.
Uses the exact shared 10-client TRAIN-only scaler/splits via the existing pilot's
prepare(). Does not change original E1-E12 or read the held-out TEST dataset.
"""
from __future__ import annotations
import argparse, csv, hashlib, io, json, re, sys, time
from pathlib import Path
import numpy as np
import torch

PROJECT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run_eq18_single_client_integration import (prepare, sha256, WEIGHTS,
    calc_local_mi, feature_rank, resource_state, risk_state, capacity_budget,
    quality_requirement, train_subset, evaluate, mask_aware_aggregate,
    select_eq18_bounded_retrained, certify_once)


def digest_state(state):
    h=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        h.update(name.encode('utf-8'));h.update(str(tuple(tensor.shape)).encode('ascii'))
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def one_client(args,cid,client,initial,classes,device,costs,d):
    rank=feature_rank(calc_local_mi(client['X_train'],client['y_train'],args.seed+cid))
    resources=resource_state(cid,args.round_index)
    risk=float(risk_state(cid,args.round_index))
    budget=float(capacity_budget(resources,WEIGHTS,args.max_features))
    required=float(quality_requirement(risk,args.quality_min,args.quality_max))
    ctx={'costs':costs,'rank':rank,'budget':budget,'target':required,'risk':risk,
         'resources':resources,'kmin':args.min_features,'kmax':args.max_features}
    initial_hash=digest_state(initial)
    base_seed=args.seed*100000+args.round_index*100+cid
    ref_q=None
    if args.full_reference:
        rstate,_=train_subset(initial,client['X_train'],client['y_train'],np.ones(d,bool),
          classes,device,args.epochs,args.batch_size,args.learning_rate,args.loss,base_seed)
        ref_q=float(evaluate(rstate,client['X_select'],client['y_select'],np.ones(d,bool),classes,device)['macro_f1'])
    seen=set()
    def train(mask):
        key=tuple(np.flatnonzero(mask).tolist())
        if key in seen:raise AssertionError('Duplicate candidate')
        seen.add(key)
        trained,sec=train_subset(initial,client['X_train'],client['y_train'],mask,classes,
            device,args.epochs,args.batch_size,args.learning_rate,args.loss,base_seed)
        score=float(evaluate(trained,client['X_select'],client['y_select'],mask,classes,device)['macro_f1'])
        return score,trained,float(sec)
    mask,state,policy=select_eq18_bounded_retrained(client,ctx,train,q_full=ref_q,
         max_candidate_trainings=args.candidate_trainings,candidate_batch=args.candidate_batch,
         starting_features=args.starting_features,max_additions=args.max_additions,max_swaps=args.max_swaps)
    cert_count=0
    def certify(m,s):
        nonlocal cert_count
        cert_count+=1
        return float(evaluate(s,client['X_cert'],client['y_cert'],m,classes,device)['macro_f1'])
    accepted_mask,accepted_state,final=certify_once(mask,state,policy,certify)
    assert cert_count==int(mask is not None)
    assert len(seen)<=args.candidate_trainings
    assert digest_state(initial)==initial_hash, 'Frozen global mutated by client work'
    if accepted_mask is not None:
        assert bool(final.get('quality_met')) and bool(final.get('certification_quality_met'))
        assert float(sum(costs[accepted_mask]))<=budget+1e-8
    row={'client_id':cid,'risk':risk,'required_quality':required,'modeled_budget':budget,
         'full_feature_selection_f1':ref_q,'selection_status':final.get('status'),
         'selection_quality':final.get('achieved_quality'),
         'best_diagnostic_quality':final.get('best_diagnostic_quality'),
         'certification_status':final.get('certification_status'),
         'certification_quality':final.get('certification_quality'),
         'candidate_trainings':len(seen),'selected_feature_count':int(mask.sum()) if mask is not None else 0,
         'selected_cost':final.get('selected_cost'),
         'accepted':bool(accepted_mask is not None),
         'accepted_feature_count':int(accepted_mask.sum()) if accepted_mask is not None else 0,
         'accepted_feature_indices':np.flatnonzero(accepted_mask).tolist() if accepted_mask is not None else [],
         'train_rows':int(len(client['y_train'])),'selection_rows':int(len(client['y_select'])),
         'certification_rows':int(len(client['y_cert'])),
         'resource_feasible':bool(final.get('resource_feasible')),
         'globally_optimal':bool(final.get('globally_optimal',False))}
    return row,accepted_mask,accepted_state,int(len(client['y_train']))


def main(args):
    ids=[int(s.strip()) for s in args.client_ids.split(',')]
    if not ids or any(cid<0 for cid in ids) or len(set(ids))!=len(ids) or len(ids)>10:
        raise ValueError('Select 1-10 distinct nonnegative client IDs')
    if not re.fullmatch('[A-Za-z0-9_-]{3,80}',args.run_name):raise ValueError('Safe --run-name required')
    out=Path(args.output_root)/args.run_name
    if (out/'RUN_COMPLETE.txt').exists():
        if args.resume: print('SKIP already completed:',out); return
        raise FileExistsError(f'Completed output exists: {out}')
    if out.exists():raise FileExistsError(f'Incomplete output exists; refusing overwrite: {out}')
    args.client_id=ids[0]
    names,encoder,clients,_,device,costs,_,_,_,_,_,initial,checkpoint=prepare(args)
    if max(ids)>=len(clients):raise ValueError('Client IDs exceed available clients')
    initial={k:v.detach().cpu().clone() for k,v in initial.items()}
    original_hash=digest_state(initial)
    print(f'EQ18 MULTICLIENT SINGLE ROUND: seed={args.seed}, clients={ids}, source={args.state_source}, device={device}')
    print(f'Quality range=[{args.quality_min},{args.quality_max}], 1 frozen global, 1 simultaneous aggregation; TEST untouched')
    t0=time.perf_counter();rows=[];states=[];masks=[];weights=[]
    for cid in ids:
        r,m,s,w=one_client(args,cid,clients[cid],initial,len(encoder.classes_),device,costs,len(names))
        rows.append(r)
        if m is not None:states.append(s);masks.append(m);weights.append(w)
        print(f"cid={cid} risk={r['risk']:.3f} target={r['required_quality']:.4f} "
              f"sel={r['selection_quality']} cert={r['certification_quality']} "
              f"status={r['certification_status']} accepted={r['accepted']}",flush=True)
    assert digest_state(initial)==original_hash,'Original state changed before aggregation'
    if not states:
        global_after={k:v.clone() for k,v in initial.items()}
        action='no_eligible_clients_global_unchanged'
    else:
        global_after=mask_aware_aggregate(states,weights,masks,initial)
        action='mask_aware_aggregation_of_only_accepted_clients'
    if not states:
        assert digest_state(initial)==digest_state(global_after)
    else:
        union=np.any(np.stack(masks),axis=0)
        for j in np.flatnonzero(~union):
            assert torch.equal(global_after['fc1.weight'][:,j],initial['fc1.weight'][:,j]),'Unused FC1 column modified'
    elapsed=time.perf_counter()-t0
    outcome={'study':'Eq18 multiple clients, single frozen global, single round (pilot only)',
       'not_full_federated_trial':True,'not_manuscript_original_quality_claim':bool(args.quality_min!=.5 or args.quality_max!=.7),
       'seed':args.seed,'client_ids':ids,'round_index':args.round_index,
       'source':args.state_source,'source_checkpoint':str(checkpoint) if checkpoint else None,
       'source_checkpoint_sha256':sha256(checkpoint) if checkpoint else None,
       'features':len(names),'classes':len(encoder.classes_),'epochs':args.epochs,
       'candidate_cap_per_client':args.candidate_trainings,'quality_min':args.quality_min,
       'quality_max':args.quality_max,'device':str(device),
       'n_clients':len(ids),'n_accepted':len(states),'n_rejected':len(ids)-len(states),
       'aggregation_action':action,'global_before_sha256':original_hash,
       'global_after_sha256':digest_state(global_after),
       'total_candidate_trainings':sum(r['candidate_trainings'] for r in rows),
       'elapsed_seconds':elapsed,'clients':rows,
       'test_access':'No held-out TEST accessed; TRAIN-only scaler + disjoint local selection/certification',
       'limitations':['E12 final checkpoint is counterfactual to round-one resource schedule',
         'Selection/certification population reuses existing E12 dataset, not new independent holdout',
         'Bounded greedy does not prove minimum cost or absence of a feasible solution',
         'No Eq18 guarantee at original threshold unless certified for each accepted client',
         'This is one aggregation round for selected clients; NOT an end-to-end FL experiment',
         'Client resource/risk values and costs are synthetic modeled proxies'],
       'code_sha256':{'runner':sha256(__file__),
         'single_client_pilot':sha256(HERE/'run_eq18_single_client_integration.py'),
         'selector':sha256(HERE/'eq18_constrained_selector_v1.py')}}
    out.mkdir(parents=True,exist_ok=False)
    (out/'RUN_INCOMPLETE.txt').write_text('Not complete\n')
    (out/'EQ18_MULTICLIENT_SUMMARY.json').write_text(json.dumps(outcome,indent=2,allow_nan=False)+'\n')
    with (out/'EQ18_MULTICLIENT_PER_CLIENT.csv').open('w',newline='') as f:
        fields=['client_id','risk','required_quality','modeled_budget','full_feature_selection_f1',
                'selection_status','selection_quality','best_diagnostic_quality','certification_status',
                'certification_quality','candidate_trainings','selected_feature_count','selected_cost',
                'accepted','accepted_feature_count','resource_feasible','globally_optimal']
        dw=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');dw.writeheader();dw.writerows(rows)
    torch.save(global_after,out/'EQ18_AGGREGATED_STATE.pt')
    lines=['# Eq18 multiple-client one-round integration (validation only)','',
       f"- Source: **{args.state_source}**, seed {args.seed}, selected clients: **{ids}**, total input clients retained for scaler: **{len(clients)}**.",
       f"- Quality min/max: **[{args.quality_min}, {args.quality_max}]**; thresholds vary with simulated per-client risk.",
       f"- Training: **{args.epochs} epochs**, cap **{args.candidate_trainings}** candidates/client.",
       f"- Accepted **{len(states)}/{len(ids)}**, rejected **{len(ids)-len(states)}/{len(ids)}**; aggregation: **{action}**.",
       f"- Candidate retrainings: **{outcome['total_candidate_trainings']}**; host seconds: {elapsed:.2f}.",'',
       '| Client | Risk | Quality target | Selection F1 | Certification F1 | Accepted | Selected cost |',
       '|---:|---:|---:|---:|---:|---|---:|']
    for r in rows:
        fmt=lambda v: '—' if v is None else f'{v:.5f}'
        lines.append(f"| {r['client_id']} | {r['risk']:.3f} | {r['required_quality']:.5f} | {fmt(r['selection_quality'])} | {fmt(r['certification_quality'])} | {'yes' if r['accepted'] else 'no'} | {fmt(r['selected_cost'])} |")
    lines+=['','**Scope limits:** TRAIN-only scaler; disjoint local selection and certification; TEST not opened. '
      'The pilot updates only an independent aggregated checkpoint in this new output folder. '
      'Original E1–E12 saved results remain unchanged. Bounded selection has no global-optimum guarantee. '
      'A warm start from E12 round 5 uses information from earlier training on the same dataset and is not an independent final evaluation. '
      'Simulated budgets and risk are not physical device measurements. No superiority claim over Fed-FeRe.','']
    (out/'EQ18_MULTICLIENT_REPORT.md').write_text('\n'.join(lines))
    (out/'RUN_INCOMPLETE.txt').unlink()
    (out/'RUN_COMPLETE.txt').write_text('Complete; experimental validation-only pilot\n')
    print('ACCEPTED:',len(states),'/',len(ids),'ACTION:',action,'REPORT:',out/'EQ18_MULTICLIENT_REPORT.md')


def cli():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--client-ids',default='0,1')
    ap.add_argument('--round-index',type=int,default=0)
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
    ap.add_argument('--data-dir',default=str(PROJECT/'data/processed'))
    ap.add_argument('--output-root',default=str(PROJECT/'DMSFA_Experiments/00_IEEE_Targets/Results/Eq18MultiClientOneRound_v1'))
    ap.add_argument('--run-name',default='seed42_clients0-1_e12_final_relaxed_2e_cand6')
    ap.add_argument('--device',choices=['auto','mps','cpu'],default='auto')
    ap.add_argument('--torch-threads',type=int,default=2)
    ap.add_argument('--no-full-reference',dest='full_reference',action='store_false')
    ap.add_argument('--resume',action='store_true')
    ap.set_defaults(full_reference=True)
    args=ap.parse_args();main(args)

if __name__=='__main__':cli()
