#!/usr/bin/env python3
"""Main, consolidated DMSFA-FL research pipeline (VALIDATION ONLY).

Paper authority: DMSFA-FL PDF2 Fig 1, Eq 18, 32-35, 38-41.
Data: CICIoT2023 project splits with client partitions derived from global TRAIN.
No final TEST CSV is read. Run results are always written to new directories.
"""
from __future__ import annotations
import argparse
import copy
import json
import sys
from datetime import datetime,timezone
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier

from e2_wrappers import run_e2_selection
from soft_formulation import select_soft_retrained, relative_target
from quality_first_formulation import select_quality_first_retrained
from resource_matched_baseline import select_ranked_budget_mask
from dmsfa_core import (IDSMLP, read_data, seed_all, resource_state, risk_state,
    feature_costs,capacity_budget,quality_requirement,calc_local_mi,feature_rank,
    train_subset,evaluate,mask_aware_aggregate,fedavg,make_mask,select_retrained,code_sha256)

ROOT=Path.cwd()
DEFAULT_OUT=Path('DMSFA_Experiments/Experiment_01/Results/QualityFirst_v4')
E2_DEFAULT_OUT=Path('DMSFA_Experiments/Experiment_02/Results/QualityFirst_v4')
METHODS=('Full-Feature','Mutual Information','Random Forest Importance','DMSFA-FL')
E2_METHODS=('Full-Feature','FFS','BFE','GA','Mutual Information','Random Forest Importance','DMSFA-FL')


def make_config(args):
    return dict(seed=args.seed,rounds=args.rounds,epochs=args.epochs,batch_size=args.batch_size,
      learning_rate=args.learning_rate,loss=args.loss,clients_limit=args.max_clients,
      validation_fraction=.20,min_features=args.min_features,max_features=args.max_features,
      qmin=args.quality_min,qmax=args.quality_max,starting_features=args.starting_features,
      max_candidate_trainings=args.candidate_trainings,
      candidate_batch=args.candidate_batch,max_additions=args.max_additions,
      greedy_epsilon=args.greedy_epsilon,mi_fallback=args.mi_fallback,
      baseline_features=args.baseline_features,selection_interval=args.selection_interval,
      rf_trees=args.rf_trees,rf_max_depth=args.rf_max_depth,rf_min_leaf=args.rf_min_leaf,
      ranking_scope=args.ranking_scope,
      resource_weights={'cpu':.35,'memory':.25,'energy':.20,'bandwidth':.20},
      feature_base_costs={},
      experiment='E2' if args.all_e2 else 'E1' if args.all_e1 else 'DMSFA',
      wrapper_settings={'train_rows':args.wrapper_train_rows,'valid_rows':args.wrapper_valid_rows,
        'epochs':args.wrapper_epochs,'evaluations':args.wrapper_evals,'candidate_width':args.wrapper_width,
        'ga_population':args.ga_population,'ga_generations':args.ga_generations} if args.all_e2 else None,
      methods=list(E2_METHODS) if args.all_e2 else list(METHODS) if args.all_e1 else ['DMSFA-FL'],
      formulation=args.formulation,compare_formulations=args.compare_formulations,
      local_cert_fraction=args.cert_fraction,soft_eps_low=args.soft_eps_low,soft_eps_high=args.soft_eps_high,
      soft_w_cost=args.soft_w_cost,soft_w_abs=args.soft_w_abs,soft_w_rel=args.soft_w_rel,
      soft_max_swaps=args.soft_max_swaps,quality_first_w_cost=args.qf_w_cost,
      quality_first_w_deficit=args.qf_w_deficit,compare_quality_first=args.compare_quality_first,
      resource_fair_only=args.resource_fair_only,resource_fair_baseline=args.resource_fair_baseline)



def prepare_disjoint_validation(clients,seed,cert_fraction):
    """Split local validation into selection and independent certification subsets.

    One-row classes are allocated to selection; both scores use the fixed global
    class inventory. The certification partition is NOT supplied to selectors.
    """
    if not 0.<cert_fraction<1.:raise ValueError('cert_fraction must be in (0,1)')
    for cid,c in enumerate(clients):
        y=np.asarray(c['y_val'])
        rng=np.random.default_rng(seed*7919+cid*991+17)
        sel=[];cert=[]
        for cl in np.unique(y):
            inds=np.flatnonzero(y==cl)
            rng.shuffle(inds)
            if len(inds)<2:
                sel.extend(inds.tolist())
                continue
            k=int(np.clip(round(len(inds)*cert_fraction),1,len(inds)-1))
            cert.extend(inds[:k].tolist())
            sel.extend(inds[k:].tolist())
        if not sel or not cert:raise ValueError(f'Client {cid}: insufficient local validation rows for disjoint certification')
        sel=np.asarray(sorted(sel),dtype=int);cert=np.asarray(sorted(cert),dtype=int)
        if np.intersect1d(sel,cert).size:raise AssertionError('Selection/certification overlap')
        c['X_select']=c['X_val'][sel].copy();c['y_select']=y[sel].copy()
        c['X_cert']=c['X_val'][cert].copy();c['y_cert']=y[cert].copy()
        c['X_val']=None;c['y_val']=None   # Prevent accidental use of combined validation.
    return clients


def record_for_mask(method,round_idx,cid,mask,state,client,context,policy,classes,device):
    # Independent *certification* data are never given to the selector.
    cert=evaluate(state,client['X_cert'],client['y_cert'],mask,classes,device)
    target=context.get('target')
    retained=context.get('relative_target',policy.get('relative_target'))
    is_dmsfa=method.startswith('DMSFA-FL')
    cert_abs=(bool(cert['macro_f1']>=target) if is_dmsfa and target is not None else None)
    cert_rel=(bool(cert['macro_f1']>=retained) if is_dmsfa and retained is not None else None)
    return dict(method=method,round=round_idx+1,client=cid,
        client_train_rows=len(client['y_train']),
        client_selection_rows=len(client['y_select']),
        client_certification_rows=len(client['y_cert']),
        selected_features=int(mask.sum()),selected_feature_indices=json.dumps(np.flatnonzero(mask).tolist()),
        certification_local_macro_f1=cert['macro_f1'],certification_local_accuracy=cert['accuracy'],
        local_val_macro_f1_post_selection=cert['macro_f1'],
        risk=context.get('risk'),required_macro_f1=target,
        relative_required_macro_f1=retained,
        full_reference_selection_macro_f1=policy.get('full_reference_quality'),
        selector_confirmed_macro_f1=policy.get('achieved_quality'),
        selector_quality_target_met=policy.get('quality_met'),
        quality_target_met=cert_abs,
        relative_retention_certified_met=cert_rel,
        quality_deficit=(max(0.,target-cert['macro_f1']) if cert_abs is not None else None),
        selection_quality_deficit=policy.get('quality_deficit'),
        relative_certification_deficit=(max(0.,retained-cert['macro_f1']) if cert_rel is not None else None),
        selection_status=policy.get('status'),
        selection_stop_reason=policy.get('stop_reason'),
        soft_objective=policy.get('soft_objective'),
        feature_cost=policy.get('selected_cost'),feature_budget=policy.get('budget'),
        resource_feasible=policy.get('resource_feasible'),
        candidate_trainings=policy.get('candidate_trainings'),
        selection_training_seconds=policy.get('training_seconds'),
        selector_wall_seconds=policy.get('selector_seconds'),
        greedy_additions=policy.get('greedy_additions'),
        backward_prunings=policy.get('backward_prunings'),
        swaps=policy.get('swaps'))


def run(args):
    cfg=make_config(args)
    seed_all(args.seed)
    torch.set_num_threads(args.torch_threads)
    device=torch.device('mps' if args.device in ('auto','mps') and torch.backends.mps.is_available() else 'cpu')
    if args.device=='mps' and device.type!='mps':raise RuntimeError('MPS requested but unavailable')
    folder=Path(args.data_dir)
    print('DMSFA-FL MAIN v4: RESOURCE-MATCHED RF COMPARISON — VALIDATION ONLY',flush=True)
    print(f'seed={args.seed}, rounds={args.rounds}, epochs={args.epochs}, device={device}, loss={args.loss}',flush=True)
    print('v4: direct retrained local F1 maximization with hard budget and risk-weighted deficit penalty.',flush=True)
    print('Separate local selection/certification partitions; absolute Eq18 quality remains explicitly reported.',flush=True)
    print('No frozen-model stopping oracle. Quality-deficient fallbacks explicitly logged.',flush=True)
    print('Do not interpret observed virtual-resource cost as physical hardware energy.',flush=True)
    print('HELD-OUT TEST DATA WILL NOT BE READ.',flush=True)
    names,le,clients,Xv,yv,_scaler=read_data(folder,args.seed,val_fraction=.20,limit_clients=args.max_clients)
    prepare_disjoint_validation(clients,args.seed,args.cert_fraction)
    d=len(names);nc=len(clients);n_classes=len(le.classes_)
    if args.compare_formulations and args.compare_quality_first:
        cfg['methods']=[m for m in cfg['methods'] if m!='DMSFA-FL']+['DMSFA-FL-Original','DMSFA-FL-Revised','DMSFA-FL-QualityFirst']
    elif args.compare_formulations:
        cfg['methods']=[m for m in cfg['methods'] if m!='DMSFA-FL']+['DMSFA-FL-Original','DMSFA-FL-Revised']
    elif args.compare_quality_first:
        cfg['methods']=[m for m in cfg['methods'] if m!='DMSFA-FL']+['DMSFA-FL-Revised','DMSFA-FL-QualityFirst']
    else:
        name={'original':'DMSFA-FL-Original','revised':'DMSFA-FL-Revised',
              'quality_first':'DMSFA-FL-QualityFirst'}[args.formulation]
        cfg['methods']=[(name if m=='DMSFA-FL' else m) for m in cfg['methods']]
    if args.resource_fair_only:
        cfg['methods']=['Random Forest Importance','RF-ResourceMatched',
                        'DMSFA-FL-Revised','DMSFA-FL-QualityFirst']
        cfg['experiment']='E2_resource_fair_auxiliary'
    elif args.resource_fair_baseline and 'RF-ResourceMatched' not in cfg['methods']:
        cfg['methods'].append('RF-ResourceMatched')
    if not (1<=args.min_features<=args.max_features<=d):
        raise ValueError(f'Invalid feature bounds for {d} available features')
    if not (1<=args.baseline_features<=d):raise ValueError('Invalid baseline feature count')
    if args.max_clients and args.max_clients<10:
        print(f'SMOKE ONLY: {nc} clients, not an official ten-client experiment.',flush=True)
    costs=feature_costs(names,cfg['feature_base_costs'])
    if args.ranking_scope=='local':
        ranking=[feature_rank(calc_local_mi(c['X_train'],c['y_train'],args.seed+cid))
                 for cid,c in enumerate(clients)]
    else:
        X=np.concatenate([c['X_train'] for c in clients]);y=np.concatenate([c['y_train'] for c in clients])
        global_rank=feature_rank(calc_local_mi(X,y,args.seed))
        ranking=[global_rank for _ in clients]
    # MI/RF and E2 wrappers use GLOBAL client-TRAIN ranking, not validation.
    need_baselines=(args.all_e1 or args.all_e2 or args.resource_fair_only or args.resource_fair_baseline)
    t_mi=time.perf_counter()
    global_rank=feature_rank(calc_local_mi(np.concatenate([c['X_train'] for c in clients]),
                                          np.concatenate([c['y_train'] for c in clients]),args.seed)) if need_baselines else None
    mi_select_seconds=time.perf_counter()-t_mi if need_baselines else None
    rf_rank=None;rf_select_seconds=None
    if need_baselines:
        t_rf=time.perf_counter()
        pooled_X=np.concatenate([c['X_train'] for c in clients]);pooled_y=np.concatenate([c['y_train'] for c in clients])
        rf=RandomForestClassifier(n_estimators=args.rf_trees,max_depth=args.rf_max_depth,
                                  min_samples_leaf=args.rf_min_leaf,n_jobs=args.torch_threads,random_state=args.seed)
        rf.fit(pooled_X,pooled_y)
        rf_rank=feature_rank(rf.feature_importances_)
        rf_select_seconds=time.perf_counter()-t_rf
    out_root=(ROOT/E2_DEFAULT_OUT if args.all_e2 and Path(args.output_root)==ROOT/DEFAULT_OUT
              else Path(args.output_root))
    dirname=f'seed{args.seed}_{args.rounds}r_{args.epochs}e_{args.loss}_{"allE2" if args.all_e2 else "allE1" if args.all_e1 else "DMSFA"}_quality_first_v4'
    if args.resource_fair_only:dirname+='_RESOURCE_FAIR'
    if args.resource_fair_baseline:dirname+='_RFBudget'
    if args.compare_formulations:dirname+='_pairedFormulations'
    if args.compare_quality_first:dirname+='_pairedQualityFirst'
    if args.run_tag:dirname+='_'+args.run_tag
    out=out_root/dirname
    if out.exists():raise FileExistsError(f'Refusing to overwrite results: {out}')
    out.mkdir(parents=True,exist_ok=False)
    (out/'RUN_INCOMPLETE.txt').write_text('Experiment incomplete unless this file is absent.\n')
    source=Path(__file__).resolve()
    manifest={'run_time_utc':datetime.now(timezone.utc).isoformat(),
       'model_architecture':[d,64,32,n_classes],
       'feature_names':names,'label_names':le.classes_.tolist(),
       'config':cfg,'source_sha256':{'runner':code_sha256(source),
                                    'core':code_sha256(source.with_name('dmsfa_core.py')),
                                    'e2_wrappers':code_sha256(source.with_name('e2_wrappers.py')),
                                    'e2_plot':code_sha256(source.with_name('e2_plot.py')),
                                    'soft_formulation':code_sha256(source.with_name('soft_formulation.py')),
                                    'quality_first_formulation':code_sha256(source.with_name('quality_first_formulation.py')),
                                    'resource_matched_baseline':code_sha256(source.with_name('resource_matched_baseline.py'))},
       'data_dir':str(folder),'client_count':nc,
       'dataset_splits':'TRAIN and global validation only; client CSVs partition global TRAIN',
       'scaler_scope':'pooled client-TRAIN only, never local/global validation',
       'MI_scope':f'{args.ranking_scope} CLIENT TRAIN only',
       'local_validation_use':'disjoint per-client selection and certification subsets; certification never used in selection or hyperparameter control',
       'certification_status':'independent subset after train/validation split; still internal data, not final TEST',
       'global_validation_use':'REPORTING ONLY; no selector/controller feedback',
       'feature_cost_model':'simulated capacity*maximum_features and additive per-feature proxy',
       'resource_matched_RF':'Global RF importance trained solely on pooled client-TRAIN; each client-round greedily selects feasible prefix under identical DMSFA cost budget and mask-aware aggregation. Fixed-28 RF is an unbounded reference and may be infeasible.',
       'risk_model':'simulated resource/risk schedules inherited from E1 trial',
       'test_data_accessed':False,
       'selector':'bounded retrained subset search. Original Eq18, revised soft-objective, and v4 quality-first distinctly labeled',
       'revised_problem':'v3 min w_cost*C/B + w_abs*(1+risk)*max(0,Q_abs-Q(S)) + w_rel*max(0,Q_full-epsilon(risk)-Q(S)); C<=B and Kmin<=K<=Kmax',
       'v4_quality_first_problem':'max Q_select(S)-qf_w_cost*C/B-qf_w_deficit*(1+risk)*max(0,Q_abs-Q_select(S)), subject to hard resource and cardinality limits',
       'selector_limitations':['Finite candidate budget, limited MI shortlist, non-additive feature interactions; cannot certify global minimum.',
           'Bounded search failure does not prove Eq18 mathematically infeasible.',
           'Quality-sufficient mask accepted only if retrained local-validated quality >= absolute risk threshold.',
           'Quality-deficient fallback participation is experimental policy, not a solution to Eq18.'],
       'aggregation':'sample-weighted shared FedAvg; DMSFA and RF-ResourceMatched use mask-aware FC1 column averaging, all other fixed-K arms standard FedAvg',
       'publication_status':'EXPLORATORY. Not full Fed-FeRe reproduction and not completed 12 experiments.',
       'experiment':'E2 (budgeted FFS/BFE/GA + E1 arms)' if args.all_e2 else 'E1 or DMSFA exploratory validation',
       'E2_limitations':'FFS/BFE use MI-restricted candidate shortlist and limited wrapper evaluations; GA has limited population/generations. These are reproducible approximations, not exhaustive reference implementations.' if args.all_e2 else None}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(f'Output directory: {out}',flush=True)
    full=np.ones(d,dtype=bool);rows=[];client_rows=[];mask_history=[];method_summaries=[]
    model=IDSMLP(d,n_classes).to(device)
    initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    wrapper_masks={};wrapper_metrics={}
    if args.all_e2:
        print('\nE2: Selecting FFS/BFE/GA masks using CLIENT-TRAIN-only wrapper split',flush=True)
        wrapper_masks,wrapper_metrics=run_e2_selection(clients,global_rank,initial,n_classes,device,args)
        (out/'e2_wrapper_selection_metrics.json').write_text(json.dumps(wrapper_metrics,indent=2))
        print('E2 training-only selections: '+str({k:int(v.sum()) for k,v in wrapper_masks.items()}),flush=True)
    import os
    try:
        import psutil
        proc=psutil.Process(os.getpid())
    except ImportError:
        proc=None
    from e2_wrappers import measure_inference_latency
    run_resource_rows=[]
    for method in cfg['methods']:
        method_wall_start=time.perf_counter();method_cpu_start=time.process_time()
        state=copy.deepcopy(initial)
        previous_masks={};prev_policies={}
        print(f'\n===== {method} =====',flush=True)
        for rnd in range(args.rounds):
            local_states=[];masks=[];weights=[];active=[]
            for cid,c in enumerate(clients):
                seed=args.seed*100000+rnd*100+cid
                ctx={};policy={};mask=None;update=None
                if method.startswith('DMSFA-FL'):
                    resources=resource_state(cid,rnd);risk=risk_state(cid,rnd)
                    budget=capacity_budget(resources,cfg['resource_weights'],args.max_features)
                    target=quality_requirement(risk,args.quality_min,args.quality_max)
                    ctx={'costs':costs,'rank':ranking[cid],'budget':budget,'target':target,
                         'risk':risk,'resources':resources,'kmin':args.min_features,'kmax':args.max_features}
                    is_revised=(method=='DMSFA-FL-Revised')
                    is_quality_first=(method=='DMSFA-FL-QualityFirst')
                    has_reference=is_revised or is_quality_first
                    if has_reference:
                        ref_mask=np.ones(d,dtype=bool)
                        ref_state,ref_seconds=train_subset(state,c['X_train'],c['y_train'],ref_mask,n_classes,device,
                            args.epochs,args.batch_size,args.learning_rate,args.loss,seed)
                        ref_selection=evaluate(ref_state,c['X_select'],c['y_select'],ref_mask,n_classes,device)['macro_f1']
                        rel_target,_=relative_target(ref_selection,risk,args.soft_eps_low,args.soft_eps_high)
                        ctx['relative_target']=rel_target
                    else:
                        ref_selection=None;ref_seconds=0.
                    reused=False
                    if cid in previous_masks and args.selection_interval>1 and rnd%args.selection_interval!=0:
                        old=previous_masks[cid]
                        # Explicit risk/quality and budget recheck before retaining mask.
                        old_cost=float(costs[old].sum())
                        if old_cost<=budget+1e-9 and args.min_features<=old.sum()<=args.max_features:
                            update,tt=train_subset(state,c['X_train'],c['y_train'],old,n_classes,device,
                                     args.epochs,args.batch_size,args.learning_rate,args.loss,seed)
                            perf=evaluate(update,c['X_select'],c['y_select'],old,n_classes,device)
                            if perf['macro_f1']>=target or (is_revised and perf['macro_f1']>=ctx['relative_target']):
                                reused=True;mask=old.copy()
                                policy={'status':('quality_sufficient_retained_mask' if perf['macro_f1']>=target else 'relative_retention_only_retained_mask'),'resource_feasible':True,
                                  'quality_met':bool(perf['macro_f1']>=target),'target':target,'achieved_quality':perf['macro_f1'],
                                  'quality_deficit':max(0.,target-perf['macro_f1']),
                                  'relative_target':ctx.get('relative_target'),
                                  'full_reference_quality':ref_selection,
                                  'candidate_trainings':1+int(has_reference),'training_seconds':tt+ref_seconds,
                                  'selector_seconds':tt,'stop_reason':'retained_mask_verified',
                                  'selected_features':int(old.sum()),'selected_cost':old_cost,
                                  'budget':budget,'risk':risk,'resources':resources}
                    if not reused:
                        def actual_trainer(candidate):
                            st,seconds=train_subset(state,c['X_train'],c['y_train'],candidate,
                                   n_classes,device,args.epochs,args.batch_size,args.learning_rate,args.loss,seed)
                            q=evaluate(st,c['X_select'],c['y_select'],candidate,n_classes,device)['macro_f1']
                            return q,st,seconds
                        if is_revised:
                            mask,update,policy=select_soft_retrained(c,ctx,actual_trainer,
                                q_full=ref_selection,max_candidate_trainings=args.candidate_trainings,
                                candidate_batch=args.candidate_batch,max_additions=args.max_additions,
                                starting_features=args.starting_features,
                                eps_low=args.soft_eps_low,eps_high=args.soft_eps_high,
                                w_cost=args.soft_w_cost,w_abs=args.soft_w_abs,w_rel=args.soft_w_rel,
                                max_swaps=args.soft_max_swaps)
                            policy['training_seconds']+=ref_seconds
                            policy['selector_seconds']+=ref_seconds
                        elif is_quality_first:
                            mask,update,policy=select_quality_first_retrained(c,ctx,actual_trainer,
                                q_full=ref_selection,relative_target=ctx['relative_target'],
                                max_candidate_trainings=args.candidate_trainings,
                                candidate_batch=args.candidate_batch,
                                starting_features=args.starting_features,
                                max_additions=args.max_additions,max_swaps=args.soft_max_swaps,
                                w_cost=args.qf_w_cost,w_deficit=args.qf_w_deficit)
                            policy['training_seconds']+=ref_seconds
                            policy['selector_seconds']+=ref_seconds
                        else:
                            mask,update,policy=select_retrained(c,state,ctx,actual_trainer,
                                max_candidate_trainings=args.candidate_trainings,
                                candidate_batch=args.candidate_batch,
                                max_additions=args.max_additions,epsilon=args.greedy_epsilon,
                                starting_features=args.starting_features,mi_fallback=args.mi_fallback)
                        if mask is None:
                            client_rows.append({'method':method,'round':rnd+1,'client':cid,
                                'selection_status':policy['status'],'resource_feasible':False,
                                'quality_target_met':False,'required_macro_f1':target,
                                'feature_budget':budget,'selected_features':0})
                            print(f'  client {cid}: resource infeasible; skipping update',flush=True)
                            continue
                    previous_masks[cid]=mask.copy();prev_policies[cid]=policy
                else:
                    if method=='RF-ResourceMatched':
                        resources=resource_state(cid,rnd);risk=risk_state(cid,rnd)
                        budget=capacity_budget(resources,cfg['resource_weights'],args.max_features)
                        mask=select_ranked_budget_mask(rf_rank,costs,budget,
                                  kmin=args.min_features,kmax=args.max_features)
                        if mask is None:
                            client_rows.append({'method':method,'round':rnd+1,'client':cid,
                                'selection_status':'resource_infeasible_skip_update',
                                'resource_feasible':False,'feature_budget':budget,
                                'selected_features':0})
                            continue
                        ctx={'risk':risk,'budget':budget}
                        policy={'selected_cost':float(costs[mask].sum()),'budget':budget,
                                'risk':risk,'resource_feasible':True,
                                'status':'train_only_RF_budget_feasible_prefix',
                                'stop_reason':'resource_budget_bound',
                                'selector_seconds':0.0,'candidate_trainings':0}
                    elif method=='Full-Feature':mask=full.copy()
                    elif method=='Mutual Information':mask=make_mask(d,global_rank[:args.baseline_features])
                    elif method=='Random Forest Importance':mask=make_mask(d,rf_rank[:args.baseline_features])
                    elif method in wrapper_masks:mask=wrapper_masks[method].copy()
                    else:raise ValueError(f'Unknown experiment method: {method}')
                    update,elapsed=train_subset(state,c['X_train'],c['y_train'],mask,n_classes,device,
                                                args.epochs,args.batch_size,args.learning_rate,args.loss,seed)
                masks.append(mask);local_states.append(update);weights.append(len(c['y_train']));active.append(cid)
                client_rows.append(record_for_mask(method,rnd,cid,mask,update,c,ctx,policy,n_classes,device))
                mask_history.append({'method':method,'round':rnd+1,'client':cid,
                    'features':[names[j] for j in np.flatnonzero(mask)]})
            if not masks:raise RuntimeError('No clients produced valid local updates')
            state=mask_aware_aggregate(local_states,weights,masks,state) if (method.startswith('DMSFA-FL') or method=='RF-ResourceMatched') else fedavg(local_states,weights)
            union=np.logical_or.reduce(masks)
            report=evaluate(state,Xv,yv,union,n_classes,device)
            # Same reporting set evaluated separately under the actual deployable masks.
            cache={};mask_f1=[]
            for mask in masks:
                k=tuple(np.flatnonzero(mask));
                if k not in cache:cache[k]=evaluate(state,Xv,yv,mask,n_classes,device)['macro_f1']
                mask_f1.append(cache[k])
            successful=sum(bool(r.get('quality_target_met')) for r in client_rows
                           if r.get('method')==method and r.get('round')==rnd+1) if method.startswith('DMSFA-FL') else None
            avg_selected=float(np.mean([m.sum() for m in masks]))
            latest=[r for r in client_rows if r.get('method')==method and r.get('round')==rnd+1]
            rel_success=sum(bool(r.get('relative_retention_certified_met')) for r in latest) if method in ('DMSFA-FL-Revised','DMSFA-FL-QualityFirst') else None
            mean_deficit=float(np.mean([r['quality_deficit'] for r in latest if r.get('quality_deficit') is not None])) if method.startswith('DMSFA-FL') else None
            row={'method':method,'round':rnd+1,'global_union_macro_f1':report['macro_f1'],
                'global_union_accuracy':report['accuracy'],
                'global_report_mean_client_mask_macro_f1':float(np.mean(mask_f1)),
                'global_report_min_client_mask_macro_f1':float(np.min(mask_f1)),
                'global_report_max_client_mask_macro_f1':float(np.max(mask_f1)),
                'mean_client_features':avg_selected,'union_features':int(union.sum()),
                'quality_success_count':successful,'relative_success_count':rel_success,
                'mean_absolute_certification_deficit':mean_deficit,'active_clients':len(masks),
                'mean_candidate_trainings':float(np.mean([
                    r.get('candidate_trainings',np.nan) for r in client_rows
                    if r.get('method')==method and r.get('round')==rnd+1])) if method.startswith('DMSFA-FL') else None}
            rows.append(row)
            print(f'  round {rnd+1}/{args.rounds}: union F1={report["macro_f1"]:.5f}; client-mask mean={row["global_report_mean_client_mask_macro_f1"]:.5f}; client features={avg_selected:.1f}; union={int(union.sum())}'+
                  (f'; ABS quality certified={successful}/{len(masks)}'+
                   (f'; relative retention={rel_success}/{len(masks)}' if method in ('DMSFA-FL-Revised','DMSFA-FL-QualityFirst') else '')
                   if method.startswith('DMSFA-FL') else ''),flush=True)
            # Atomic incremental checkpoints, so long runs preserve progress.
            pd.DataFrame(rows).to_csv(out/'validation_round_metrics.csv',index=False)
            pd.DataFrame(client_rows).to_csv(out/'client_round_metrics.csv',index=False)
            (out/'mask_history.json').write_text(json.dumps(mask_history,indent=2))
            torch.save(state,out/f'{method.replace("-","_").replace(" ","_")}_latest.pt')
        end_wall=time.perf_counter()-method_wall_start
        end_cpu=time.process_time()-method_cpu_start
        # CPU process utilization proxy is CPU-time/wall-time, not platform hardware utilization.
        rss_mb=float(proc.memory_info().rss/1e6) if proc is not None else None
        latency=measure_inference_latency(state,Xv,union,n_classes,device) if args.all_e2 else {}
        client_latency=None
        if args.all_e2:
            lat_cache={}
            lat_list=[]
            for mask in masks:
                k=tuple(np.flatnonzero(mask))
                if k not in lat_cache:
                    lat_cache[k]=measure_inference_latency(state,Xv,mask,n_classes,device)['ms_per_sample']
                lat_list.append(lat_cache[k])
            client_latency=float(np.mean(lat_list))
        selected_seconds=(wrapper_metrics[method]['selection_wall_seconds'] if method in wrapper_metrics
              else mi_select_seconds if method=='Mutual Information'
              else rf_select_seconds if method in ('Random Forest Importance','RF-ResourceMatched')
              else sum(float(r.get('selector_wall_seconds') or 0.) for r in client_rows
                   if r.get('method')==method) if method.startswith('DMSFA-FL') else 0.)
        row.update({'method_wall_seconds':end_wall,'method_process_cpu_seconds':end_cpu,
                    'process_cpu_time_ratio_percent':(100*end_cpu/end_wall if end_wall>0 else None),
                    'process_rss_mb_at_method_end':rss_mb,
                    'inference_latency_ms_per_sample':latency.get('ms_per_sample'),
                    'inference_batch_samples':latency.get('samples'),
                    'mean_client_inference_latency_ms_per_sample':client_latency,
                    'feature_selection_wall_seconds':selected_seconds})
        run_resource_rows.append({'method':method,**{k:row[k] for k in (
             'method_wall_seconds','method_process_cpu_seconds','process_cpu_time_ratio_percent',
             'process_rss_mb_at_method_end','inference_latency_ms_per_sample',
             'inference_batch_samples','mean_client_inference_latency_ms_per_sample',
             'feature_selection_wall_seconds')}})
        method_summaries.append(row.copy())
    summary=pd.DataFrame(method_summaries)
    summary.to_csv(out/'final_validation_summary.csv',index=False)
    if args.all_e2:
        pd.DataFrame(run_resource_rows).to_csv(out/'e2_instrumentation_metrics.csv',index=False)
        # No physical GPU or device energy metrics are inferred from process CPU/RSS.
        print('E2: process CPU-time ratio/RSS/inference latency are measurement proxies; no physical IoT hardware measurements.',flush=True)
    (out/'RUN_INCOMPLETE.txt').unlink()
    (out/'RUN_COMPLETE.txt').write_text('Validation-only run complete. This is not final test evaluation.\n')
    print('\n===== MAIN CONSOLIDATED FINAL VALIDATION =====',flush=True)
    print(summary[['method','global_union_macro_f1','global_report_mean_client_mask_macro_f1',
                   'mean_client_features','union_features','quality_success_count',
                   'relative_success_count','mean_absolute_certification_deficit']].round(5).to_string(index=False),flush=True)
    if args.all_e2:
        try:
            from e2_plot import make_figures
            make_figures(out)
        except ImportError as exc:
            print(f'Optional E2 PNG charts not generated (matplotlib unavailable): {exc}',flush=True)
    print(f'\nResults saved: {out}',flush=True)
    print('TEST CSV WAS NOT OPENED. Existing experiments not modified.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--data-dir',default=str(ROOT/'data/processed'))
    p.add_argument('--output-root',default=str(ROOT/DEFAULT_OUT))
    p.add_argument('--run-tag',default='',help='Unique suffix to avoid overwriting previous run')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--rounds',type=int,default=2)
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--learning-rate',type=float,default=.001)
    p.add_argument('--loss',choices=['balanced','standard'],default='balanced')
    p.add_argument('--device',choices=['auto','mps','cpu'],default='auto')
    p.add_argument('--torch-threads',type=int,default=2)
    p.add_argument('--all-e1',action='store_true',help='Run official E1 arm names: Full, MI, RF, DMSFA')
    p.add_argument('--all-e2',action='store_true',help='Run E2: Full, budgeted FFS/BFE/GA, MI, RF, DMSFA')
    p.add_argument('--wrapper-train-rows',type=int,default=1200)
    p.add_argument('--wrapper-valid-rows',type=int,default=400)
    p.add_argument('--wrapper-epochs',type=int,default=1)
    p.add_argument('--wrapper-evals',type=int,default=60)
    p.add_argument('--wrapper-width',type=int,default=3)
    p.add_argument('--ga-population',type=int,default=10)
    p.add_argument('--ga-generations',type=int,default=6)
    p.add_argument('--max-clients',type=int,default=None,help='For SMOKE TEST ONLY, train first N clients')
    p.add_argument('--baseline-features',type=int,default=20)
    p.add_argument('--rf-trees',type=int,default=40)
    p.add_argument('--rf-max-depth',type=int,default=16)
    p.add_argument('--rf-min-leaf',type=int,default=2)
    p.add_argument('--min-features',type=int,default=6)
    p.add_argument('--max-features',type=int,default=39)
    p.add_argument('--quality-min',type=float,default=.5)
    p.add_argument('--quality-max',type=float,default=.7)
    p.add_argument('--starting-features',type=int,default=20)
    p.add_argument('--candidate-trainings',type=int,default=12,help='Total actual subset retrainings per client-round, including initial and fallback')
    p.add_argument('--candidate-batch',type=int,default=4)
    p.add_argument('--max-additions',type=int,default=16)
    p.add_argument('--greedy-epsilon',type=float,default=.0001)
    p.add_argument('--ranking-scope',choices=['local','global'],default='local')
    p.add_argument('--selection-interval',type=int,default=1,
                   help='Only attempt retaining last mask between rechecks if quality and budget verified')
    p.add_argument('--mi-fallback',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--formulation',choices=['original','revised','quality_first'],default='revised')
    p.add_argument('--compare-formulations',action='store_true',help='Side-by-side original/revised mask selection')
    p.add_argument('--compare-quality-first',action='store_true',help='Compare revised v3 with quality-first v4 (optionally also original)')
    p.add_argument('--resource-fair-only',action='store_true',help='Auxiliary E2 run: fixed RF, budget-matched RF, v3 and v4; skip expensive wrappers')
    p.add_argument('--resource-fair-baseline',action='store_true',help='Append budget-matched RF to full E1/E2 methods')
    p.add_argument('--qf-w-cost',type=float,default=.005,help='v4 normalized feature-cost penalty')
    p.add_argument('--qf-w-deficit',type=float,default=.75,help='v4 risk-weighted absolute-quality-deficit penalty')
    p.add_argument('--cert-fraction',type=float,default=.5,help='Share of local validation withheld from feature selection for independent certification')
    p.add_argument('--soft-eps-low',type=float,default=.01,help='Allowed F1 loss vs full reference at highest risk')
    p.add_argument('--soft-eps-high',type=float,default=.04,help='Allowed F1 loss vs full reference at lowest risk')
    p.add_argument('--soft-w-cost',type=float,default=.01)
    p.add_argument('--soft-w-abs',type=float,default=1.)
    p.add_argument('--soft-w-rel',type=float,default=1.)
    p.add_argument('--soft-max-swaps',type=int,default=2)
    args=p.parse_args()
    if args.self_test:
        from test_main import self_test
        from test_e2 import self_test_e2
        from test_v3 import self_test_v3
        from test_v4 import self_test_v4
        self_test()
        self_test_e2()
        self_test_v3()
        return self_test_v4()
    if args.all_e1 and args.all_e2:p.error('--all-e1 and --all-e2 are mutually exclusive')
    if args.resource_fair_only and (args.all_e1 or args.all_e2 or args.compare_formulations or args.compare_quality_first):
        p.error('--resource-fair-only is standalone; do not combine with --all-e2 or formulation comparisons')
    if args.all_e2 and (args.wrapper_evals<args.baseline_features or args.wrapper_width<1 or
        args.wrapper_train_rows<50 or args.wrapper_valid_rows<30 or args.wrapper_epochs<1 or
        args.ga_population<3 or args.ga_generations<1):
        p.error('Invalid E2 wrapper search settings')
    if args.rounds<1 or args.epochs<1 or args.candidate_trainings<1 or args.batch_size<1 or args.torch_threads<1:
        p.error('Training parameters must be positive')
    if args.selection_interval<1 or args.candidate_batch<1 or args.rf_trees<1 or args.rf_min_leaf<1 or args.rf_max_depth<1:
        p.error('Invalid selection settings')
    if args.max_clients is not None and args.max_clients<1:p.error('max-clients must be positive')
    if not 0<=args.quality_min<=args.quality_max<=1:p.error('Quality limits must be in [0,1]')
    if args.starting_features<args.min_features:p.error('Starting features must >= min features')
    if not (0<args.cert_fraction<1):p.error('certification fraction must be in (0,1)')
    if not (0<=args.soft_eps_low<=args.soft_eps_high<=1):p.error('Invalid soft tolerance values')
    if min(args.soft_w_cost,args.soft_w_abs,args.soft_w_rel,args.qf_w_cost,args.qf_w_deficit)<0 or args.soft_max_swaps<0:
        p.error('Invalid soft objective weights or swap budget')
    run(args)

if __name__=='__main__':main()
