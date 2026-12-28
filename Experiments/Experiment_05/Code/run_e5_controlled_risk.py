#!/usr/bin/env python3
"""E5 controlled-risk sensitivity of unchanged DMSFA-FL v4 quality-first selector.

One global initialization, no FL round aggregation: hold seed, client TRAIN,
selection/certification split, resource profile, feature costs and local training
seed fixed for all three supplied risk levels. The risk signal changes the
required absolute quality and v4 risk-weighted objective; the candidate training
and selection scores remain the same for any given mask. Thus this isolates risk
policy response (NOT a complete multi-round risk-adaptive federated evaluation).

No held-out TEST data ever loaded. The original Eq18 is NOT proved or changed.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, sys, time
from datetime import datetime, timezone
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[3]
CORE=PROJECT/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
if not (CORE/'dmsfa_core.py').exists():
    raise SystemExit('Missing installed v4 Shared_Code. Install DMSFA_E2_ResourceMatched_RF_Comparison.zip first.')
sys.path.insert(0,str(CORE))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dmsfa_core import (IDSMLP,read_data,seed_all,resource_state,feature_costs,
    capacity_budget,quality_requirement,calc_local_mi,feature_rank,train_subset,evaluate)
from quality_first_formulation import select_quality_first_retrained
from run_dmsfa_fl import prepare_disjoint_validation
from soft_formulation import relative_target

RISKS=(.2,.5,.8)
WEIGHTS={'cpu':.35,'memory':.25,'energy':.20,'bandwidth':.20}


def select_for_risk(client,risk,context,full_q,trainer,args):
    target=quality_requirement(risk,args.quality_min,args.quality_max)
    relative,_=relative_target(full_q,risk,args.soft_eps_low,args.soft_eps_high)
    ctx={**context,'risk':risk,'target':target}
    mask,state,policy=select_quality_first_retrained(client,ctx,trainer,
        q_full=full_q,relative_target=relative,
        max_candidate_trainings=args.candidate_trainings,
        candidate_batch=args.candidate_batch,
        starting_features=args.starting_features,
        max_additions=args.max_additions,
        max_swaps=args.max_swaps,
        w_cost=args.qf_w_cost,w_deficit=args.qf_w_deficit)
    return mask,state,policy,target


def graph_results(df, out):
    by=df.groupby('risk',as_index=False).agg(
      features=('selected_features','mean'),
      quality=('certification_macro_f1','mean'),
      required=('required_quality','mean'))
    fig,ax=plt.subplots(figsize=(7,4.2))
    ax.plot(by.risk,by.features,'o-',label='Selected features')
    ax.set(xlabel='Controlled risk input (rho)',ylabel='Mean selected features',title='E5 — selected features vs supplied risk')
    ax.set_xticks(list(RISKS));ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(out/'E5_risk_vs_feature_count.png',dpi=175);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.2))
    ax.plot(by.risk,by.quality,'o-',label='Independent certification Macro-F1')
    ax.plot(by.risk,by.required,'s--',label='Required absolute Macro-F1')
    ax.set(xlabel='Controlled risk input (rho)',ylabel='Macro-F1',title='E5 — achieved vs required quality',ylim=(0,1))
    ax.set_xticks(list(RISKS));ax.grid(alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(out/'E5_risk_vs_required_quality.png',dpi=175);plt.close(fig)


def run(args):
    if args.candidate_trainings<2 or args.min_features<1 or args.starting_features<args.min_features:
        raise ValueError('Invalid selector parameters')
    if args.max_features<args.min_features or args.epochs<1 or not 0<args.cert_fraction<1:
        raise ValueError('Invalid feature/epoch/split parameters')
    seed_all(args.seed);torch.set_num_threads(args.torch_threads)
    device=torch.device('mps' if args.device in ('mps','auto') and torch.backends.mps.is_available() else 'cpu')
    if args.device=='mps' and device.type!='mps':raise RuntimeError('MPS unavailable')
    out=Path(args.output_root)/f'seed{args.seed}_r1_{args.epochs}e_cand{args.candidate_trainings}'
    if (out/'RUN_COMPLETE.txt').exists():
        if args.resume:
            print(f'SKIP completed E5: {out}',flush=True);return
        raise FileExistsError(f'Completed run exists: {out}')
    if out.exists():raise FileExistsError(f'Partial E5 exists; refusing overwrite: {out}')
    out.mkdir(parents=True)
    (out/'RUN_INCOMPLETE.txt').write_text('Incomplete; do not use in figures.\n')
    names,enc,clients,_,_,_=read_data(args.data_dir,args.seed,val_fraction=.20,limit_clients=args.max_clients)
    prepare_disjoint_validation(clients,args.seed,args.cert_fraction)
    d=len(names)
    if args.max_features>d:raise ValueError(f'At most {d} available features')
    nc=len(enc.classes_)
    costs=feature_costs(names)
    model=IDSMLP(d,nc).to(device)
    initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    manifest={
      'timestamp_utc':datetime.now(timezone.utc).isoformat(),
      'type':'E5 controlled risk policy sensitivity; one initialization, no federated aggregation',
      'original_algorithm':'DMSFA v4 revised quality-first selector; not Eq18 certified minimum sufficiency',
      'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'config':{k:v for k,v in vars(args).items() if isinstance(v,(str,int,float,bool,type(None)))},
      'risk_values':list(RISKS),'quality_policy':'Q_required(rho) = 0.50 + 0.20 * rho',
      'train_seed_rule':'seed*100000 + 0*100 + cid, fixed across risk',
      'risk_independent_values':'model init, client data splits, fixed round-1 resource state, costs, training seed, full-model reference',
      'scope':'10 simulated clients when max_clients omitted; five seeds recommended',
      'source_data':'CICIoT2023 TRAIN + disjoint local selection/certification only. TEST NEVER loaded',
      'cache':'Identical feature masks trained once per client across risk levels; identical TRAIN and selection F1',
      'not_claimed':'Physical IoT risk estimator, hardware budgets, end-to-end dynamic FL, 10 percent FedFeRe gain or Eq18 proof'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(f'E5 v4 CONTROLLED RISK: seed={args.seed} clients={len(clients)} device={device}; one fixed model, no FL aggregation',flush=True)
    print('rho=[0.2,0.5,0.8], targets=[0.54,0.60,0.66]. TRAIN/SELECTION/CERT only; TEST not read.',flush=True)
    t0=time.perf_counter()
    rows=[]; masks=[]; cache_stats=[]
    for cid,c in enumerate(clients):
        res=resource_state(cid,0)
        budget=capacity_budget(res,WEIGHTS,args.max_features)
        ranking=feature_rank(calc_local_mi(c['X_train'],c['y_train'],args.seed+cid))
        train_seed=args.seed*100000+cid
        full=np.ones(d,dtype=bool)
        fullst,fullseconds=train_subset(initial,c['X_train'],c['y_train'],full,nc,device,
            args.epochs,args.batch_size,args.learning_rate,args.loss,train_seed)
        qfull=evaluate(fullst,c['X_select'],c['y_select'],full,nc,device)['macro_f1']
        fullcert=evaluate(fullst,c['X_cert'],c['y_cert'],full,nc,device)['macro_f1']
        cache={};client_training_seconds=fullseconds
        def trainer(mask):
            nonlocal client_training_seconds
            key=tuple(np.flatnonzero(mask).tolist())
            if key not in cache:
                st,elapsed=train_subset(initial,c['X_train'],c['y_train'],mask,nc,device,
                    args.epochs,args.batch_size,args.learning_rate,args.loss,train_seed)
                score=evaluate(st,c['X_select'],c['y_select'],mask,nc,device)['macro_f1']
                cache[key]=(score,st,elapsed)
                client_training_seconds+=elapsed
            score,st,elapsed=cache[key]
            return score,st,elapsed
        context={'costs':costs,'rank':ranking,'budget':budget,
                 'resources':res,'kmin':args.min_features,'kmax':args.max_features}
        risk_to_mask={}
        for risk in RISKS:
            start=time.perf_counter()
            mask,trained,policy,target=select_for_risk(c,risk,context,qfull,trainer,args)
            if mask is None:
                rows.append({'seed':args.seed,'client':cid,'risk':risk,'required_quality':target,
                   'status':'resource_infeasible','selected_features':0,'selected_cost':None,
                   'budget':budget,'resource_violation':False,'absolute_quality_met':False,
                   'certification_macro_f1':None,'selection_macro_f1':None,
                   'full_selection_macro_f1':qfull,'full_certification_macro_f1':fullcert,
                   'num_unique_candidates_cached_so_far':len(cache),
                   'policy_search_wall_seconds':time.perf_counter()-start})
                continue
            cert=evaluate(trained,c['X_cert'],c['y_cert'],mask,nc,device)
            actual_cost=float(costs[mask].sum())
            row=dict(seed=args.seed,client=cid,risk=risk,required_quality=target,
                status=policy['status'],selected_features=int(mask.sum()),
                selected_cost=actual_cost,budget=budget,
                resource_violation=bool(actual_cost>budget+1e-8),
                absolute_quality_met=bool(cert['macro_f1']>=target),
                certification_macro_f1=float(cert['macro_f1']),
                selection_macro_f1=float(policy['achieved_quality']),
                full_selection_macro_f1=float(qfull),
                full_certification_macro_f1=float(fullcert),
                quality_deficit=max(0.,target-cert['macro_f1']),
                num_unique_candidates_cached_so_far=len(cache),
                policy_selector_trainings=policy['selector_candidate_trainings'],
                policy_search_wall_seconds=time.perf_counter()-start,
                selection_status=policy.get('stop_reason'))
            rows.append(row)
            risk_to_mask[risk]=mask
            masks.append({'seed':args.seed,'client':cid,'risk':risk,
                          'feature_indices':np.flatnonzero(mask).tolist(),
                          'feature_names':[names[j] for j in np.flatnonzero(mask)]})
        mask_diff=[]
        for a,b in zip(RISKS[:-1],RISKS[1:]):
            if a in risk_to_mask and b in risk_to_mask:
                ma,mb=risk_to_mask[a],risk_to_mask[b]
                mask_diff.append({'risk_from':a,'risk_to':b,'features_added':int((~ma & mb).sum()),
                  'features_removed':int((ma & ~mb).sum()),'mask_changed':bool(np.any(ma!=mb))})
        cache_stats.append({'client':cid,'unique_candidate_trainings':len(cache),
           'full_reference_training_seconds':fullseconds,
           'total_shared_training_seconds':client_training_seconds,
           'mask_changes':mask_diff})
        print('  client %02d: %s | unique mask trainings=%d | risk mask changes=%s'%(
            cid,', '.join(f'rho={x["risk"]:.1f} K={x["selected_features"]} F1={x["certification_macro_f1"]:.4f}'
            for x in rows if x['client']==cid and x['certification_macro_f1'] is not None),
            len(cache),sum(v['mask_changed'] for v in mask_diff)),flush=True)
        pd.DataFrame(rows).to_csv(out/'client_risk_metrics.csv',index=False)
    df=pd.DataFrame(rows)
    df.to_csv(out/'client_risk_metrics.csv',index=False)
    (out/'mask_history.json').write_text(json.dumps(masks,indent=2))
    (out/'selection_cache_audit.json').write_text(json.dumps(cache_stats,indent=2))
    summaries=[]
    for risk in RISKS:
        g=df[df.risk==risk]
        successes=int(g.absolute_quality_met.sum());bad=int(g.resource_violation.sum())
        summaries.append(dict(risk=risk,required_quality=quality_requirement(risk,args.quality_min,args.quality_max),
          clients=len(g),mean_selected_features=float(g.selected_features.mean()),
          mean_cert_macro_f1=float(g.certification_macro_f1.mean()),
          worst_cert_macro_f1=float(g.certification_macro_f1.min()),
          quality_successes=successes,resource_violations=bad))
    sm=pd.DataFrame(summaries);sm.to_csv(out/'risk_summary.csv',index=False)
    changed=0;comparable=0
    for audit in cache_stats:
        for change in audit['mask_changes']:
            changed+=int(change['mask_changed']);comparable+=1
    report=['# E5 — controlled risk sensitivity, DMSFA v4 (validation only)','',
      'Same model initializer, TRAIN, disjoint SELECTION/CERTIFICATION, simulated resource budget and training seed at each risk.',
      'This is an **isolated selector-policy sensitivity test**, not a multi-round FL experiment or original Eq18 proof.','',
      '| Risk rho | Required Macro-F1 | Clients | Selected features | Certified Macro-F1 | Quality successes | Simulated budget violations |',
      '|---:|---:|---:|---:|---:|---:|---:|']
    for x in summaries:
        report.append(f'| {x["risk"]:.1f} | {x["required_quality"]:.2f} | {x["clients"]} | {x["mean_selected_features"]:.2f} | {x["mean_cert_macro_f1"]:.5f} | {x["quality_successes"]}/{x["clients"]} | {x["resource_violations"]} |')
    report.extend(['',f'**Selected mask transitions across adjacent risk levels:** {changed}/{comparable} client transitions.',
      '', 'A risk-varying target is not itself evidence of risk-responsive feature masks or achieved minimum sufficiency.',
      'Risk inputs were supplied experimentally; no real-world risk estimator was trained.',
      'Resource budgets are simulated, not physical CPU/RAM/energy/network measurements.',
      'No held-out TEST data used. No Fed-FeRe or ≥10% claim.',''])
    (out/'E5_RISK_REPORT.md').write_text('\n'.join(report))
    graph_results(df,out)
    summary={'seed':args.seed,'complete':True,'clients':len(clients),'risks':summaries,
      'mask_changes':changed,'mask_transitions':comparable,
      'shared_candidate_trainings_total':int(sum(x['unique_candidate_trainings'] for x in cache_stats)),
      'wall_seconds':time.perf_counter()-t0,
      'scope':'validation only, single fixed initial global model, independent client certification; no FL aggregation'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    (out/'RUN_INCOMPLETE.txt').unlink()
    (out/'RUN_COMPLETE.txt').write_text('E5 validation-only controlled-risk run complete. Held-out TEST untouched.\n')
    print('\n===== E5 CONTROLLED RISK SUMMARY =====',flush=True)
    print(sm.to_string(index=False),flush=True)
    print(f'MASK TRANSITIONS: changed {changed}/{comparable}; REPORT: {out/"E5_RISK_REPORT.md"}',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,default=42)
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
    ap.add_argument('--loss',choices=('standard','balanced'),default='balanced')
    ap.add_argument('--data-dir',default=str(PROJECT/'data/processed'))
    ap.add_argument('--output-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_05/Results/ControlledRisk_v4'))
    ap.add_argument('--device',choices=('auto','mps','cpu'),default='auto')
    ap.add_argument('--torch-threads',type=int,default=2)
    ap.add_argument('--max-clients',type=int,default=None,help='Synthetic smoke/test only; do not report as full E5')
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args();run(args)
if __name__=='__main__':main()
