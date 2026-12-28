#!/usr/bin/env python3
"""E4: controlled simulated resource profiles for the *unchanged* DMSFA-FL v4 selector.

R1-R4 vary available CPU, memory, energy and bandwidth simultaneously. For each
client, freeze TRAIN, disjoint SELECTION/CERTIFICATION, risk, checkpoint and
local training seed. Vary ONLY the simulated resource state/capacity budget.
Retrain bounded candidate subsets independently per profile to avoid hidden
runtime benefits from caching across profiles. This is a LOCAL selector-policy
sensitivity diagnostic, NOT a multi-round FL trial or real IoT-device experiment.
No held-out TEST CSV is loaded.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, resource, sys, time
from datetime import datetime, timezone
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[3]
CORE=PROJECT/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
if not (CORE/'dmsfa_core.py').is_file():
    raise SystemExit(f'Missing original v4 Shared_Code: {CORE}')
sys.path.insert(0,str(CORE))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dmsfa_core import (IDSMLP,read_data,seed_all,resource_state,risk_state,
    feature_costs,capacity_budget,quality_requirement,calc_local_mi,feature_rank,
    train_subset,evaluate,masked)
from quality_first_formulation import select_quality_first_retrained
from run_dmsfa_fl import prepare_disjoint_validation
from soft_formulation import relative_target

WEIGHTS={'cpu':.35,'memory':.25,'energy':.20,'bandwidth':.20}
# Exact declared controlled profile multipliers of the SAME client/round resources
PROFILES=(('R1_highly_constrained',.55),('R2_moderately_constrained',.75),
          ('R3_reference',1.0),('R4_resource_rich',1.25))


def profile_resources(res,factor):
    return {k:float(np.clip(float(res[k])*factor,0.,1.)) for k in WEIGHTS}


def peak_process_rss_mb():
    """Process high-water memory, not device peak; macOS returns bytes, Linux KiB."""
    val=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(val)/(1024**2 if sys.platform=='darwin' else 1024.)


def load_reference(args,d,n_classes,device):
    if args.state_source=='fresh':
        state=IDSMLP(d,n_classes).to(device).state_dict()
        return {k:v.detach().cpu().clone() for k,v in state.items()},'fresh_seeded_initial_model',None
    path=Path(args.reference_model) if args.reference_model else (PROJECT/
        'DMSFA_Experiments/Experiment_12/Results/ControlledAblation_v4'/
        f'seed{args.seed}_5r_3e_balanced_cand12/full/final_model.pt')
    if not path.is_file():
        raise FileNotFoundError(f'Expected saved E12 v4 final checkpoint: {path}; '
          'use --state-source fresh only for an explicitly separate diagnostic.')
    state=torch.load(path,map_location='cpu',weights_only=True)
    expected=IDSMLP(d,n_classes).state_dict()
    if set(state)!=set(expected) or any(state[k].shape!=expected[k].shape for k in expected):
        raise ValueError(f'Checkpoint not compatible with {d}-input {n_classes}-class v4 model: {path}')
    return {k:v.detach().cpu().clone() for k,v in state.items()},'E12_full_v4_final_global_checkpoint',str(path)


@torch.no_grad()
def batch_forward_ms_per_sample(state,X,mask,n_classes,device,repeats=12,max_rows=256):
    """Exploratory synchronized batch-256 forward timing; excludes transfer/preprocessing.

    Masks features on CPU *before* the timing region; tensor is on device once.
    This is NOT one-packet latency, an actual IoT deployment, or an energy sample.
    """
    n=min(max_rows,len(X))
    if not n:return float('nan')
    model=IDSMLP(X.shape[1],n_classes).to(device)
    model.load_state_dict(state)
    model.eval()
    xb=torch.from_numpy(masked(X[:n],mask)).to(device)
    for _ in range(5):_ = model(xb)
    if device.type=='mps':torch.mps.synchronize()
    if device.type=='cuda':torch.cuda.synchronize()
    st=time.perf_counter()
    for _ in range(repeats):_ = model(xb)
    if device.type=='mps':torch.mps.synchronize()
    if device.type=='cuda':torch.cuda.synchronize()
    return float((time.perf_counter()-st)*1000/(repeats*n))


def charts(df,out):
    group=df.groupby(['profile','order'],as_index=False).agg(
        mean_budget=('budget','mean'),mean_features=('selected_features','mean'),
        mean_cost=('selected_cost','mean'),mean_f1=('certification_macro_f1','mean'),
        mean_target=('required_quality','mean'),mean_cpu_sec=('host_cpu_seconds','mean'),
        mean_selector_sec=('selector_wall_seconds','mean'))
    group=group.sort_values('order')
    fig,ax=plt.subplots(figsize=(8,4.7))
    ax.plot(group.profile,group.mean_features,'o-',label='Selected features')
    ax.plot(group.profile,group.mean_budget,'s--',label='Effective budget (feature-cost proxy)')
    ax.set(xlabel='Simulated resource profile',ylabel='Feature count / feature-cost proxy',
           title='E4 — budget and selected feature count')
    ax.tick_params(axis='x',rotation=15);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'E4_profile_vs_features_budget.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.7))
    ax.plot(group.profile,group.mean_f1,'o-',label='Independent certification Macro-F1')
    ax.plot(group.profile,group.mean_target,'s--',label='Required absolute Macro-F1')
    ax.set(xlabel='Simulated resource profile',ylabel='Macro-F1',title='E4 — quality vs resource profile',ylim=(0,1))
    ax.tick_params(axis='x',rotation=15);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'E4_profile_vs_quality.png',dpi=170);plt.close(fig)


def run(args):
    if not 0<args.cert_fraction<1 or args.epochs<1 or args.candidate_trainings<2:
        raise ValueError('Invalid validation split, epochs, or candidate count')
    if not 1<=args.min_features<=args.starting_features<=args.max_features:
        raise ValueError('Invalid min/starting/max cardinalities')
    if args.inference_repeats<1:raise ValueError('Inference repeats must be >=1')
    seed_all(args.seed);torch.set_num_threads(args.torch_threads)
    dev=torch.device('mps' if args.device in ('auto','mps') and torch.backends.mps.is_available() else 'cpu')
    if args.device=='mps' and dev.type!='mps':raise RuntimeError('MPS requested but unavailable')
    output=Path(args.output_root)/f'seed{args.seed}_{args.state_source}_{args.epochs}e_cand{args.candidate_trainings}'
    if (output/'RUN_COMPLETE.txt').exists():
        if args.resume:
            print(f'SKIP completed E4: {output}',flush=True);return
        raise FileExistsError(f'Completed E4 run already exists: {output}')
    if output.exists():raise FileExistsError(f'Partial E4 output exists: {output}; will not overwrite')
    features,enc,clients,_,_,_=read_data(args.data_dir,args.seed,val_fraction=.20,limit_clients=args.max_clients)
    prepare_disjoint_validation(clients,args.seed,args.cert_fraction)
    n_features=len(features);n_classes=len(enc.classes_)
    if args.max_features>n_features:raise ValueError(f'max-features {args.max_features} > {n_features}')
    ref,ref_name,ref_path=load_reference(args,n_features,n_classes,dev)
    costs=feature_costs(features)
    output.mkdir(parents=True,exist_ok=False)
    (output/'RUN_INCOMPLETE.txt').write_text('E4 is incomplete, do not use.\n')
    report_config={k:v for k,v in vars(args).items() if isinstance(v,(str,int,float,bool,type(None)))}
    manifest={'time_utc':datetime.now(timezone.utc).isoformat(),
      'study':'E4 simulated resource-profile sensitivity of original v4 quality-first selector',
      'reference_state':ref_name,'reference_checkpoint':ref_path,'seed':args.seed,
      'profiles':[{ 'name':name,'factor':factor } for name,factor in PROFILES],
      'resource_definition':'For each client, scale original round-1 CPU, memory, energy, bandwidth independently with same profile factor; clip 0..1, then B=39*weighted sum',
      'resource_weights':WEIGHTS,
      'frozen_across_profiles':'client TRAIN, SELECTION, CERT, feature costs/ranking, risk, quality target, starting checkpoint, local seed, losses, epochs',
      'selection':'Unchanged quality-first greedy; per-profile candidate retraining independent with its own cache; no cross-profile reuse',
      'validation':'TRAIN + disjoint SELECTION and reporting-only CERT; held-out TEST not opened',
      'scope':'one starting checkpoint, one local retraining per candidate; NOT full federated rounds, NOT deployed IoT clients',
      'host_metrics':'process CPU seconds per client-profile; process peak RSS per entire E4 run (not per device/profile); warm synchronized batch forward timings',
      'limitations':'Resource profiles/costs simulated, neither physical energy nor real network bytes; no original Eq18 minimum-sufficiency proof; risk held fixed; no >10% claim',
      'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'config':report_config,'platform':platform.platform()}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    rows=[];masks=[];transitions=[];total_begin=time.perf_counter()
    print(f'E4 original-v4 resource profiles: seed={args.seed} clients={len(clients)} initial={ref_name} device={dev}',flush=True)
    print('R1=.55x, R2=.75x, R3=1.0x, R4=1.25x (each resource capped at 1). Fixed risk; TEST untouched; no FL aggregation.',flush=True)
    for cid,c in enumerate(clients):
        risk=risk_state(cid,0)
        target=quality_requirement(risk,args.quality_min,args.quality_max)
        ranking=feature_rank(calc_local_mi(c['X_train'],c['y_train'],args.seed+cid))
        init_resources=resource_state(cid,0)
        train_seed=args.seed*100000+cid
        fullmask=np.ones(n_features,dtype=bool)
        fullst,_=train_subset(ref,c['X_train'],c['y_train'],fullmask,n_classes,dev,
            args.epochs,args.batch_size,args.learning_rate,args.loss,train_seed)
        full_selection=evaluate(fullst,c['X_select'],c['y_select'],fullmask,n_classes,dev)['macro_f1']
        full_cert=evaluate(fullst,c['X_cert'],c['y_cert'],fullmask,n_classes,dev)['macro_f1']
        relative,_=relative_target(full_selection,risk,args.soft_eps_low,args.soft_eps_high)
        masks_by_profile=[]
        for order,(prof,fac) in enumerate(PROFILES):
            t0=time.perf_counter();cpu0=time.process_time()
            res=profile_resources(init_resources,fac)
            budget=capacity_budget(res,WEIGHTS,args.max_features)
            cache={}
            def train_mask(mask):
                key=tuple(np.flatnonzero(mask).tolist())
                if key not in cache:
                    state,secs=train_subset(ref,c['X_train'],c['y_train'],mask,n_classes,dev,
                        args.epochs,args.batch_size,args.learning_rate,args.loss,train_seed)
                    q=evaluate(state,c['X_select'],c['y_select'],mask,n_classes,dev)['macro_f1']
                    cache[key]=(q,state,secs)
                return cache[key]
            context={'costs':costs,'rank':ranking,'budget':budget,'risk':risk,
                     'target':target,'resources':res,'kmin':args.min_features,'kmax':args.max_features}
            mask,state,policy=select_quality_first_retrained(c,context,train_mask,
               q_full=full_selection,relative_target=relative,
               max_candidate_trainings=args.candidate_trainings,candidate_batch=args.candidate_batch,
               starting_features=args.starting_features,max_additions=args.max_additions,
               max_swaps=args.max_swaps,w_cost=args.qf_w_cost,w_deficit=args.qf_w_deficit)
            if mask is None:
                cert_f1=float('nan');cost=0.;count=0;lat=float('nan')
                masks_by_profile.append(None)
                selection_f1=float('nan');status=policy['status']
            else:
                quality=evaluate(state,c['X_cert'],c['y_cert'],mask,n_classes,dev)
                cert_f1=float(quality['macro_f1']);cost=float(costs[mask].sum());count=int(mask.sum())
                lat=batch_forward_ms_per_sample(state,c['X_cert'],mask,n_classes,dev,args.inference_repeats)
                masks_by_profile.append(mask)
                selection_f1=float(policy['achieved_quality']);status=policy['status']
            wall=time.perf_counter()-t0;cpu=time.process_time()-cpu0
            row={'seed':args.seed,'client':cid,'profile':prof,'order':order,'resource_factor':fac,
                 'risk':risk,'required_quality':target,'cpu_capacity':res['cpu'],
                 'memory_capacity':res['memory'],'energy_capacity':res['energy'],
                 'bandwidth_capacity':res['bandwidth'],'budget':budget,
                 'selected_features':count,'selected_cost':cost,
                 'resource_violation':bool(cost>budget+1e-8),'quality_met':bool(cert_f1>=target),
                 'certification_macro_f1':cert_f1,'selection_macro_f1':selection_f1,
                 'full_reference_cert_macro_f1':float(full_cert),'full_reference_sel_macro_f1':float(full_selection),
                 'selector_candidate_trainings':int(policy['selector_candidate_trainings']),
                 'selector_wall_seconds':wall,'host_cpu_seconds':cpu,
                 'batch_forward_ms_per_sample':lat,'status':status,
                 'profile_unique_mask_trainings':len(cache)}
            rows.append(row)
            masks.append({'seed':args.seed,'client':cid,'profile':prof,
                'feature_indices':np.flatnonzero(mask).tolist() if mask is not None else None,
                'mask_status':status})
            print(f'  client {cid:02d} {prof}: B={budget:.2f} K={count:2d} F1={cert_f1:.4f} '
                  f'cost={cost:.1f} target_met={row["quality_met"]} candidates={len(cache)}',flush=True)
            pd.DataFrame(rows).to_csv(output/'client_profile_metrics.csv',index=False)
        for order in range(len(PROFILES)-1):
            ma,mb=masks_by_profile[order:order+2]
            if ma is not None and mb is not None:
                transitions.append({'seed':args.seed,'client':cid,'from':PROFILES[order][0],
                    'to':PROFILES[order+1][0],'mask_changed':bool(np.any(ma!=mb)),
                    'feature_count_change':int(mb.sum()-ma.sum()),
                    'added':int((~ma & mb).sum()),'removed':int((ma & ~mb).sum())})
    df=pd.DataFrame(rows);df.to_csv(output/'client_profile_metrics.csv',index=False)
    pd.DataFrame(transitions).to_csv(output/'mask_transitions.csv',index=False)
    (output/'mask_history.json').write_text(json.dumps(masks,indent=2))
    summaries=[]
    for order,(p,f) in enumerate(PROFILES):
        x=df[df.profile==p]
        summaries.append({'profile':p,'order':order,'factor':f,'clients':len(x),
            'mean_cpu_capacity':float(x.cpu_capacity.mean()),'mean_memory_capacity':float(x.memory_capacity.mean()),
            'mean_energy_capacity':float(x.energy_capacity.mean()),'mean_bandwidth_capacity':float(x.bandwidth_capacity.mean()),
            'mean_budget':float(x.budget.mean()),'mean_selected_features':float(x.selected_features.mean()),
            'mean_selected_cost':float(x.selected_cost.mean()),
            'mean_cert_macro_f1':float(x.certification_macro_f1.mean()),
            'worst_cert_macro_f1':float(x.certification_macro_f1.min()),
            'quality_successes':int(x.quality_met.sum()),'resource_violations':int(x.resource_violation.sum()),
            'mean_host_cpu_seconds':float(x.host_cpu_seconds.mean()),
            'mean_selector_wall_seconds':float(x.selector_wall_seconds.mean()),
            'mean_batch_forward_ms_per_sample':float(x.batch_forward_ms_per_sample.mean())})
    sm=pd.DataFrame(summaries);sm.to_csv(output/'profile_summary.csv',index=False)
    charts(df,output)
    changed=sum(t['mask_changed'] for t in transitions)
    lower=sum(t['feature_count_change']<0 for t in transitions)
    report=['# E4 — Current v4 controlled resource-profile experiment (VALIDATION ONLY)','',
      'The unchanged v4 quality-first selector was evaluated at four **simulated** resource profiles using the same starting E12 checkpoint, local TRAIN ranking, risk, training seed, and disjoint selection/certification split.','',
      '| Resource profile | Mean budget (proxy) | Mean features | Mean client-cert Macro-F1 | Quality successes | Simulated violations |',
      '|---|---:|---:|---:|---:|---:|']
    for s in summaries:
        report.append(f'| {s["profile"]} | {s["mean_budget"]:.2f} | {s["mean_selected_features"]:.2f} | {s["mean_cert_macro_f1"]:.5f} | {s["quality_successes"]}/{s["clients"]} | {s["resource_violations"]} |')
    report.extend(['',f'Changed adjacent-profile feature masks: **{changed}/{len(transitions)}**. Decreases in feature count despite increased simulated resources: **{lower}/{len(transitions)}**.',
       '','**Measurement boundaries:** CPU seconds are host-process CPU time; selector wall includes independent local candidate training and certification. A host-process peak RSS high-water mark is recorded for the whole run; it is NOT IoT client peak memory or per-profile RAM. Forward-pass timing is a synchronized batched microbenchmark excluding data transfer and acquisition, NOT packet latency. Simulated resource fractions are inputs, not measured device CPU, memory, battery or bandwidth.','',
       '**Scientific scope:** Single frozen checkpoint with fresh local candidate training; no federated aggregation, deployed devices, energy telemetry, true network traffic, proven minimum-sufficient solution, or held-out TEST use. Target failures must remain reported.','','See `manifest.json`, `client_profile_metrics.csv`, `profile_summary.csv`, `mask_transitions.csv`, and generated figures for reproducibility.',''])
    (output/'E4_RESOURCE_PROFILE_REPORT.md').write_text('\n'.join(report))
    summary={'seed':args.seed,'complete':True,'clients':len(clients),'profiles':summaries,
       'mask_transitions':len(transitions),'changed_masks':int(changed),
       'feature_count_nonmonotone_decreases':int(lower),
       'host_process_peak_rss_mb':peak_process_rss_mb(),
       'host_process_cpu_seconds_whole_run':time.process_time(),
       'run_wall_seconds':time.perf_counter()-total_begin,
       'limits':'E4 simulated local selector profile sensitivity only; no FL rounds or held-out TEST'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    (output/'RUN_INCOMPLETE.txt').unlink()
    (output/'RUN_COMPLETE.txt').write_text('E4 controlled-v4 profiles complete; held-out TEST untouched.\n')
    print('\n===== E4 V4 RESOURCE PROFILE SUMMARY =====',flush=True)
    print(sm[['profile','mean_budget','mean_selected_features','mean_cert_macro_f1','quality_successes','resource_violations']].to_string(index=False),flush=True)
    print(f'MASK TRANSITIONS {changed}/{len(transitions)}, nonmonotone feature-count decreases {lower}',flush=True)
    print(f'REPORT: {output/"E4_RESOURCE_PROFILE_REPORT.md"}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--candidate-trainings',type=int,default=12)
    p.add_argument('--candidate-batch',type=int,default=3)
    p.add_argument('--max-additions',type=int,default=16)
    p.add_argument('--max-swaps',type=int,default=2)
    p.add_argument('--starting-features',type=int,default=23)
    p.add_argument('--min-features',type=int,default=6)
    p.add_argument('--max-features',type=int,default=39)
    p.add_argument('--quality-min',type=float,default=.50)
    p.add_argument('--quality-max',type=float,default=.70)
    p.add_argument('--qf-w-cost',type=float,default=.005)
    p.add_argument('--qf-w-deficit',type=float,default=.75)
    p.add_argument('--soft-eps-low',type=float,default=.01)
    p.add_argument('--soft-eps-high',type=float,default=.04)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--learning-rate',type=float,default=.001)
    p.add_argument('--cert-fraction',type=float,default=.50)
    p.add_argument('--loss',choices=('balanced','standard'),default='balanced')
    p.add_argument('--state-source',choices=('v4_final','fresh'),default='v4_final')
    p.add_argument('--reference-model',default=None)
    p.add_argument('--data-dir',default=str(PROJECT/'data/processed'))
    p.add_argument('--output-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_04/Results/ResourceProfiles_v4'))
    p.add_argument('--device',choices=('auto','mps','cpu'),default='auto')
    p.add_argument('--torch-threads',type=int,default=2)
    p.add_argument('--inference-repeats',type=int,default=12)
    p.add_argument('--max-clients',type=int,default=None,help='Synthetic smoke-test only; NOT a full E4')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args();run(args)
if __name__=='__main__':main()
