#!/usr/bin/env python3
"""E3 current-v4 *bounded* minimum-sufficiency feasibility audit.

Official E3 budgets: 6,10,15,20,25,30,39 (or valid subset for d). For each
client, shared initialized model, local TRAIN-only MI ranking, paired training
seed and a disjoint local SELECTION/CERTIFICATION split. Compare:
  - unconstrained cardinality grid, with *original* resource budget audited;
  - cheapest-compatible MI-ordered cardinality grid, constrained by simulated B;
  - unchanged v4 quality-first retrained selector, also bound by simulated B.

Select smallest tested subset meeting absolute risk-dependent F1 on SELECTION
only; CERTIFICATION is reporting-only. A failed bounded search NEVER proves
that no sufficient subset exists. TEST file is not opened; no FL rounds occur.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from datetime import datetime, timezone
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[3]
CORE=PROJECT/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
if not (CORE/'dmsfa_core.py').is_file():raise SystemExit('Missing original v4 Shared_Code dmsfa_core.py')
sys.path.insert(0,str(CORE))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dmsfa_core import (IDSMLP,read_data,seed_all,resource_state,risk_state,
    feature_costs,capacity_budget,quality_requirement,calc_local_mi,feature_rank,
    train_subset,make_mask,masked)
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score
from quality_first_formulation import select_quality_first_retrained
from run_dmsfa_fl import prepare_disjoint_validation
from soft_formulation import relative_target

DEFAULT_K=(6,10,15,20,25,30,39)
WEIGHTS={'cpu':.35,'memory':.25,'energy':.20,'bandwidth':.20}


def feasible_ranked_mask(ranking,costs,budget,k):
    """Exact-K, cost-feasible rank-first greedy; None if even cheapest K fail.

    Before including each ranked feature, reserve minimal remaining cost for
    the as-yet-unfilled cardinality. This is a deterministic feasible heuristic,
    NOT an exhaustive optimization over all K-subsets.
    """
    ranking=np.asarray(ranking,dtype=int);costs=np.asarray(costs,dtype=float)
    d=len(costs)
    if len(ranking)!=d or set(ranking)!=set(range(d)) or not 1<=k<=d:raise ValueError('Bad ranking/K')
    if not np.isfinite(budget):raise ValueError('Bad budget')
    if float(sum(sorted(costs)[:k]))>budget+1e-9:return None
    chosen=[];cost=0.
    for pos,j in enumerate(ranking):
        if len(chosen)==k:break
        needs=k-len(chosen)-1
        remain=[int(idx) for idx in ranking[pos+1:]]
        if len(remain)<needs:continue
        if cost+float(costs[j])+sum(sorted(float(costs[h]) for h in remain)[:needs]) <=budget+1e-9:
            chosen.append(int(j));cost+=float(costs[j])
    if len(chosen)!=k:raise AssertionError('Feasibility constructive algorithm failed')
    return make_mask(d,chosen)


@torch.no_grad()
def score_subset(state,X,y,mask,classes,device,batch_size=2048):
    model=IDSMLP(X.shape[1],classes).to(device);model.load_state_dict(state);model.eval()
    pred=[]
    for j in range(0,len(y),batch_size):
        xb=torch.from_numpy(masked(X[j:j+batch_size],mask)).to(device)
        pred.append(model(xb).argmax(dim=1).cpu().numpy())
    pred=np.concatenate(pred)
    return {'macro_f1':float(f1_score(y,pred,labels=np.arange(classes),average='macro',zero_division=0)),
       'accuracy':float(accuracy_score(y,pred)),
       'balanced_accuracy':float(balanced_accuracy_score(y,pred))}


def load_reference(args,d,classes,device):
    if args.state_source=='fresh':
        return {k:v.detach().cpu().clone() for k,v in IDSMLP(d,classes).to(device).state_dict().items()},'fresh_seeded_initial_model',None
    path=Path(args.reference_model) if args.reference_model else (PROJECT/
        'DMSFA_Experiments/Experiment_12/Results/ControlledAblation_v4'/
        f'seed{args.seed}_5r_3e_balanced_cand12/full/final_model.pt')
    if not path.is_file():
        raise FileNotFoundError(f'Required E12 five-round full-v4 checkpoint missing: {path}. '
          'Use --state-source fresh for separate initial-model diagnostic; do not silently substitute it.')
    state=torch.load(path,map_location='cpu',weights_only=True)
    template=IDSMLP(d,classes).state_dict()
    if set(state)!=set(template) or any(state[k].shape!=template[k].shape for k in template):
        raise ValueError(f'Checkpoint incompatible with current v4 MLP: {path}')
    return {k:v.detach().cpu().clone() for k,v in state.items()},'E12_full_v4_final_global_checkpoint',str(path)


def chart(df,out):
    grid=df[df['condition'].isin(['fixed_topk_unbounded','fixed_topk_budgeted'])]
    grp=grid.groupby(['condition','requested_k'],as_index=False).agg(
      f1=('certification_macro_f1','mean'),
      selection_f1=('selection_macro_f1','mean'),
      feasible_frac=('resource_feasible','mean'))
    fig,ax=plt.subplots(figsize=(7.4,4.5))
    for method,g in grp.groupby('condition'):
        ax.plot(g.requested_k,g.f1,'o-',label=method.replace('_',' '))
    v4=df[df.condition=='v4_quality_first']
    if len(v4):ax.scatter([v4.selected_features.mean()],[v4.certification_macro_f1.mean()],s=95,marker='*',label='v4 chosen (mean)')
    ax.axhline(df[df.condition=='full_39']['required_quality'].mean() if (df.condition=='full_39').any() else df.required_quality.mean(),color='gray',linestyle='--',alpha=.7,label='Mean absolute quality target')
    ax.set(xlabel='Number of selected features (K)',ylabel='Independent certification Macro-F1',title='E3 — fixed budgets and v4 subset (diagnostic)')
    ax.set_ylim(0,1);ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(out/'E3_quality_vs_features.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.4,4.5))
    for method,g in grp.groupby('condition'):
        ax.plot(g.requested_k,g.feasible_frac,'o-',label=method.replace('_',' '))
    ax.set(xlabel='Fixed feature count K',ylabel='Fraction satisfying simulated resource budget',title='E3 — resource feasibility vs K',ylim=(-.05,1.05));ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(out/'E3_resource_feasibility_vs_features.png',dpi=170);plt.close(fig)


def run(args):
    if args.epochs<1 or args.candidate_trainings<2 or not 0<args.cert_fraction<1:
        raise ValueError('Invalid study settings')
    grid=tuple(sorted(set(int(x) for x in args.feature_grid)))
    if any(k<1 for k in grid):raise ValueError('Grid cardinalities must be positive')
    if args.min_features<1 or args.min_features>args.max_features or args.starting_features<args.min_features:
        raise ValueError('Invalid v4 subset settings')
    if args.state_source=='v4_final' and (args.epochs!=3 or args.candidate_trainings!=12):
        print('Note: v4 final-model checkpoint came from E12 5r/3e/cand12; subsequent E3 local settings may differ.',flush=True)
    seed_all(args.seed);torch.set_num_threads(args.torch_threads)
    dev=torch.device('mps' if args.device in ('auto','mps') and torch.backends.mps.is_available() else 'cpu')
    if args.device=='mps' and dev.type!='mps':raise RuntimeError('MPS requested but unavailable')
    tag=f'seed{args.seed}_{args.state_source}_{args.epochs}e_cand{args.candidate_trainings}'
    out=Path(args.output_root)/tag
    if (out/'RUN_COMPLETE.txt').is_file():
        if args.resume:print(f'SKIP E3 completed {out}',flush=True);return
        raise FileExistsError(f'Completed output exists {out}')
    if out.exists():raise FileExistsError(f'Partial output exists; refusing overwrite {out}')
    names,enc,clients,_,_,_=read_data(args.data_dir,args.seed,val_fraction=.20,limit_clients=args.max_clients)
    prepare_disjoint_validation(clients,args.seed,args.cert_fraction)
    d=len(names);classes=len(enc.classes_)
    if args.max_features>d or any(x>d for x in grid):raise ValueError(f'Requested K > available d={d}')
    costs=feature_costs(names)
    reference,source,checkpoint=load_reference(args,d,classes,dev)
    out.mkdir(parents=True,exist_ok=False);(out/'RUN_INCOMPLETE.txt').write_text('Do not cite: incomplete.\n')
    t0=time.perf_counter()
    manifest={'title':'E3 v4 minimum-sufficiency bounded-grid diagnostic','time_utc':datetime.now(timezone.utc).isoformat(),
      'source':source,'checkpoint':checkpoint,'seed':args.seed,'feature_grid':grid,'model':[d,64,32,classes],
      'data':'TRAIN + local SELECTION/CERTIFICATION only; never opens held-out TEST',
      'v4':'Original installed v4 quality-first heuristic unchanged, not Eq18 proof',
      'scope':'Single frozen model initialization / checkpoint; independent retraining for each mask; no federated rounds',
      'validation_split':'Per-client local validation split into SELECTION vs untouched-for-choice CERTIFICATION',
      'target':'0.50+0.20*risk_state(client_id, round_index=0)',
      'resource':'Simulated v4 round-1 resource_state, original feature_costs and capacity_budget',
      'grid':'Fixed top-K MI from local TRAIN; budgeted is rank-first cost-constrained top-K (not global optimum)',
      'posthoc':'Minimum via selection only; certification NEVER used to pick masks; bounded grid not proof of global minimum',
      'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'args':{k:v for k,v in vars(args).items() if isinstance(v,(str,int,float,bool,type(None)))}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    rows=[];chosen=[];masks=[]
    print(f'E3 v4 FIXED-K FEASIBILITY seed={args.seed} clients={len(clients)} initial={source} device={dev}',flush=True)
    print(f'K-grid={list(grid)}; local TRAIN ranking; independent SELECTION/CERT; held-out TEST untouched; no FL aggregation',flush=True)
    for cid,c in enumerate(clients):
        risk=risk_state(cid,0);target=quality_requirement(risk,args.quality_min,args.quality_max)
        resources=resource_state(cid,0);budget=capacity_budget(resources,WEIGHTS,args.max_features)
        ranking=feature_rank(calc_local_mi(c['X_train'],c['y_train'],args.seed+cid))
        train_seed=args.seed*100000+cid
        cache={}
        def train_mask(mask):
            key=tuple(np.flatnonzero(mask).tolist())
            if key not in cache:
                state,seconds=train_subset(reference,c['X_train'],c['y_train'],mask,classes,dev,
                    args.epochs,args.batch_size,args.learning_rate,args.loss,train_seed)
                sel=score_subset(state,c['X_select'],c['y_select'],mask,classes,dev)
                cert=score_subset(state,c['X_cert'],c['y_cert'],mask,classes,dev)
                cache[key]=(state,float(seconds),sel,cert)
            return cache[key]
        def add_row(condition,mask,k,extra=None):
            st,seconds,sel,cert=train_mask(mask)
            cost=float(costs[mask].sum());feasible=bool(cost<=budget+1e-8)
            rec=dict(seed=args.seed,client=cid,condition=condition,requested_k=k,
              risk=risk,required_quality=target,selected_features=int(mask.sum()),
              feature_cost=cost,resource_budget=budget,resource_feasible=feasible,
              resource_violation=not feasible,
              selection_macro_f1=sel['macro_f1'],certification_macro_f1=cert['macro_f1'],
              selection_balanced_accuracy=sel['balanced_accuracy'],certification_balanced_accuracy=cert['balanced_accuracy'],
              selection_accuracy=sel['accuracy'],certification_accuracy=cert['accuracy'],
              selection_quality_met=bool(sel['macro_f1']>=target),
              certification_quality_met=bool(cert['macro_f1']>=target),
              training_seconds=seconds)
            if extra:rec.update(extra)
            rows.append(rec)
            masks.append({'seed':args.seed,'client':cid,'condition':condition,'requested_k':k,
              'feature_indices':np.flatnonzero(mask).tolist()})
            return rec
        full=make_mask(d,range(d));full_rec=add_row('full_39',full,d)
        for k in grid:
            top=make_mask(d,ranking[:k])
            add_row('fixed_topk_unbounded',top,k)
            mask=feasible_ranked_mask(ranking,costs,budget,k)
            if mask is not None:
                add_row('fixed_topk_budgeted',mask,k)
        rel,_=relative_target(full_rec['selection_macro_f1'],risk,args.soft_eps_low,args.soft_eps_high)
        def trainer(mask):
            state,seconds,sel,_=train_mask(mask)
            return sel['macro_f1'],state,seconds
        ctx={'costs':costs,'rank':ranking,'budget':budget,'risk':risk,
             'target':target,'resources':resources,'kmin':args.min_features,'kmax':args.max_features}
        v4mask,v4state,policy=select_quality_first_retrained(c,ctx,trainer,
          q_full=full_rec['selection_macro_f1'],relative_target=rel,
          max_candidate_trainings=args.candidate_trainings,candidate_batch=args.candidate_batch,
          starting_features=args.starting_features,max_additions=args.max_additions,
          max_swaps=args.max_swaps,w_cost=args.qf_w_cost,w_deficit=args.qf_w_deficit)
        if v4mask is not None:
            v4=add_row('v4_quality_first',v4mask,int(v4mask.sum()),
              {'v4_stop_reason':policy.get('stop_reason'),'v4_quality_status':policy.get('status'),
               'v4_candidate_trainings':policy.get('selector_candidate_trainings')})
        else:v4=None
        client_rows=[x for x in rows if x['client']==cid]
        def min_selection(typ):
            possible=[x for x in client_rows if x['condition']==typ and x['selection_quality_met']
                     and x['resource_feasible']]
            return min(possible,key=lambda x:(x['selected_features'],x['feature_cost'],
                   -x['selection_macro_f1'])) if possible else None
        chosenbudget=min_selection('fixed_topk_budgeted')
        chosenunbounded=min_selection('fixed_topk_unbounded')
        feasible_grid=[x for x in client_rows if x['condition']=='fixed_topk_budgeted']
        best_feasible=max(feasible_grid,key=lambda x:x['selection_macro_f1']) if feasible_grid else None
        chosen.append(dict(seed=args.seed,client=cid,risk=risk,target=target,budget=budget,
          full_f1=full_rec['certification_macro_f1'],
          full_selection_f1=full_rec['selection_macro_f1'],
          full_quality_met=full_rec['certification_quality_met'],full_resource_feasible=full_rec['resource_feasible'],
          smallest_tested_feasible_k=(chosenbudget['selected_features'] if chosenbudget else None),
          smallest_tested_feasible_k_cert_success=(chosenbudget['certification_quality_met'] if chosenbudget else None),
          smallest_tested_unbounded_k=(chosenunbounded['selected_features'] if chosenunbounded else None),
          best_tested_feasible_grid_selection_f1=(best_feasible['selection_macro_f1'] if best_feasible else None),
          best_tested_feasible_grid_certification_f1=(best_feasible['certification_macro_f1'] if best_feasible else None),
          best_tested_feasible_grid_k=(best_feasible['selected_features'] if best_feasible else None),
          v4_k=(v4['selected_features'] if v4 else None),
          v4_f1=(v4['certification_macro_f1'] if v4 else None),
          v4_selection_f1=(v4['selection_macro_f1'] if v4 else None),
          v4_quality_met=(v4['certification_quality_met'] if v4 else False),
          unique_trained_masks=len(cache),
          observed_feasible_grid_success=(chosenbudget is not None)))
        print(f' client {cid:02d}: rho={risk:.2f} Q_req={target:.2f} B={budget:.1f} '
              f'full39_cert={full_rec["certification_macro_f1"]:.4f} '
              f'best_feasible_grid_cert={(best_feasible["certification_macro_f1"] if best_feasible else float("nan")):.4f} '
              f'v4_K={(v4["selected_features"] if v4 else -1)} '
              f'v4_cert={(v4["certification_macro_f1"] if v4 else float("nan")):.4f} '
              f'K_min_sel={(chosenbudget["selected_features"] if chosenbudget else "none")} '
              f'cached_masks={len(cache)}',flush=True)
        pd.DataFrame(rows).to_csv(out/'all_candidate_metrics.csv',index=False)
        pd.DataFrame(chosen).to_csv(out/'client_feasibility.csv',index=False)
    frame=pd.DataFrame(rows);cl=pd.DataFrame(chosen)
    (out/'mask_history.json').write_text(json.dumps(masks,indent=2))
    summary={'seed':args.seed,'complete':True,'clients':len(cl),'state_source':source,
      'full_reference_cert_f1_mean':float(cl.full_f1.mean()),
      'full_reference_target_successes':int(cl.full_quality_met.sum()),
      'full_reference_resource_feasible':int(cl.full_resource_feasible.sum()),
      'tested_budgeted_grid_selection_sufficient_clients':int(cl.observed_feasible_grid_success.sum()),
      'tested_budgeted_grid_independent_cert_sufficient_clients':int(sum(
            x is True or x==True for x in cl.smallest_tested_feasible_k_cert_success if pd.notna(x))),
      'v4_cert_f1_mean':float(cl.v4_f1.mean()),
      'v4_target_successes':int(cl.v4_quality_met.sum()),
      'v4_mean_features':float(cl.v4_k.mean()),
      'total_unique_trained_masks':int(cl.unique_trained_masks.sum()),
      'resource_violations_budgeted_and_v4':int(frame[frame.condition.isin(['fixed_topk_budgeted','v4_quality_first'])].resource_violation.sum()),
      'seconds':time.perf_counter()-t0,
      'warning':'No quality success in tested grid is NOT proof of global infeasibility or mathematical minimum-sufficiency'}
    chart(frame,out)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    report=['# E3 — v4 minimum-sufficiency feasibility (bounded grid; validation only)','',
       f'- Seed: **{args.seed}**; clients: **{len(cl)}**; reference state: **{source}**.',
       f'- Fixed candidate budgets: **{list(grid)}**; held-out TEST never read.',
       '- Top-K ranking fitted using client-local TRAIN only. Same checkpoint, local training seed and split for all candidate masks.',
       '- Minimum reported is **minimum among tested cardinalities meeting SELECTION quality**; independent CERTIFICATION is reporting-only.',
       '- Resource budget is a simulated proxy. No original Eq18 mathematical guarantee or global search optimality.','',
       '| Quantity | Result |','|---|---:|',
       f'| Full-39 mean independent certification Macro-F1 | {summary["full_reference_cert_f1_mean"]:.5f} |',
       f'| Full-39 certification target successes | {summary["full_reference_target_successes"]}/{len(cl)} |',
       f'| Full-39 simulated resource feasible | {summary["full_reference_resource_feasible"]}/{len(cl)} |',
       f'| Budgeted fixed-K grid meets SELECTION quality | {summary["tested_budgeted_grid_selection_sufficient_clients"]}/{len(cl)} |',
       f'| Chosen grid subset also meets independent CERTIFICATION | {summary["tested_budgeted_grid_independent_cert_sufficient_clients"]}/{len(cl)} |',
       f'| v4 mean independent certification Macro-F1 | {summary["v4_cert_f1_mean"]:.5f} |',
       f'| v4 certification target successes | {summary["v4_target_successes"]}/{len(cl)} |',
       f'| v4 average selected features | {summary["v4_mean_features"]:.2f} |',
       f'| Tested unique client-mask trainings | {summary["total_unique_trained_masks"]} |',
       f'| Resource violations (budgeted grid + v4) | {summary["resource_violations_budgeted_and_v4"]} |','',
       'Full-39 is a quality reference **without a resource-cap constraint**. It may exceed client budgets.',
       'The fixed-cardinality grid is coarse; a sufficient untested subset may exist even if all tested subsets fail.',
       'A passed selection threshold does not guarantee independent client certification.',
       'This is a checkpoint-based local feasibility probe, not a multi-round federated result or a final TEST evaluation.','']
    (out/'E3_FEASIBILITY_REPORT.md').write_text('\n'.join(report))
    (out/'RUN_INCOMPLETE.txt').unlink()
    (out/'RUN_COMPLETE.txt').write_text('Complete E3 diagnostic; held-out TEST untouched.\n')
    print('\n===== E3 FEASIBILITY SUMMARY =====',flush=True)
    for k,v in summary.items():
        if k not in ('warning','state_source'):print(f' {k}: {v}',flush=True)
    print(f'REPORT: {out/"E3_FEASIBILITY_REPORT.md"}',flush=True)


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
    p.add_argument('--feature-grid',nargs='+',type=int,default=DEFAULT_K)
    p.add_argument('--quality-min',type=float,default=.50)
    p.add_argument('--quality-max',type=float,default=.70)
    p.add_argument('--qf-w-cost',type=float,default=.005)
    p.add_argument('--qf-w-deficit',type=float,default=.75)
    p.add_argument('--soft-eps-low',type=float,default=.01)
    p.add_argument('--soft-eps-high',type=float,default=.04)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--learning-rate',type=float,default=.001)
    p.add_argument('--cert-fraction',type=float,default=.50)
    p.add_argument('--loss',choices=['standard','balanced'],default='balanced')
    p.add_argument('--state-source',choices=['fresh','v4_final'],default='v4_final',
        help='v4_final uses saved 5-round E12 full-v4 global checkpoint; fresh is separate initial model diagnostic')
    p.add_argument('--reference-model',default=None)
    p.add_argument('--data-dir',default=str(PROJECT/'data/processed'))
    p.add_argument('--output-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_03/Results/FeasibilityGrid_v4'))
    p.add_argument('--device',choices=['auto','mps','cpu'],default='auto')
    p.add_argument('--torch-threads',type=int,default=2)
    p.add_argument('--max-clients',type=int,default=None,help='Synthetic smoke only; never label as full E3')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args();run(args)
if __name__=='__main__':main()
