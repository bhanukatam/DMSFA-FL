#!/usr/bin/env python3
"""E7 validation-only binary vs original multiclass IDS, v4 and full-feature FedAvg.

Uses actual local federated rounds, the EXACT existing E12 'full' selector,
original documented client partitions/scaler/selection/cert splits. Does NOT load
held-out TEST. Binary means BENIGN=0, every other original source label=ATTACK=1.
Multiclass means original unmerged LabelEncoder labels, without superclass merging.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, sys, time
from datetime import datetime, timezone
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[3]
CORE=PROJECT/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
E12=PROJECT/'DMSFA_Experiments/Experiment_12/Code'
for src in [CORE/'dmsfa_core.py',CORE/'run_dmsfa_fl.py',E12/'run_e12_ablation.py']:
    if not src.is_file():raise SystemExit(f'Missing existing v4 dependency: {src}')
sys.path.insert(0,str(CORE));sys.path.insert(0,str(E12))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from dmsfa_core import IDSMLP,read_data,seed_all,feature_costs,calc_local_mi,feature_rank,train_subset,masked,mask_aware_aggregate,fedavg
from run_dmsfa_fl import prepare_disjoint_validation
from run_e12_ablation import select_and_train,true_context

TASKS=('binary','multiclass')
METHODS=('dmsfa','full_fedavg')

def sha_file(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def state_hash(state,keys=None):
    h=hashlib.sha256()
    for k in sorted(keys or state.keys()):h.update(k.encode());h.update(state[k].numpy().tobytes())
    return h.hexdigest()

def prepare_task(data_dir,seed,task,clients_count,cert_fraction):
    names,encoder,clients,Xglobal,yg,scaler=read_data(data_dir,seed,val_fraction=.2,limit_clients=clients_count)
    original=encoder.classes_.tolist()
    benign=[i for i,n in enumerate(original) if n.strip().upper()=='BENIGN']
    if len(benign)!=1:raise ValueError(f'Expected exactly one original BENIGN label; found {benign}. Classes={original}')
    benign_id=benign[0]
    # IMPORTANT: split local validation according to original 34 classes before
    # binary collapsing, giving identical *row assignments* for both tasks.
    prepare_disjoint_validation(clients,seed,cert_fraction)
    if task=='binary':
        def map_y(y):return np.where(np.asarray(y)==benign_id,0,1).astype(np.int64)
        for c in clients:
            for key in ('y_train','y_select','y_cert'):c[key]=map_y(c[key])
        labels=['BENIGN','ATTACK']; yg=map_y(yg)
    else: labels=original
    if len(set(yg))<2:raise ValueError('Global validation lacks necessary classes')
    if task=='binary' and any(len(np.unique(c['y_train']))<2 for c in clients):
        raise ValueError('Some client has no benign or attack examples in binary TRAIN')
    # all source CSVs are train/validation or client partitions. test.csv excluded.
    split=Path(data_dir)/'splits'
    source_sig={'train_sha256':sha_file(split/'train.csv'),
                'validation_sha256':sha_file(split/'validation.csv'),
                'client_files_sha256':{p.name:sha_file(p) for p in sorted((Path(data_dir)/'clients').glob('client_*.csv'))},
                'scaler_mean_sha256':hashlib.sha256(scaler.mean_.tobytes()).hexdigest(),
                'original_class_inventory_sha256':hashlib.sha256(json.dumps(original).encode()).hexdigest()}
    return names,original,labels,benign_id,clients,Xglobal,yg,source_sig

@torch.no_grad()
def predict(state,X,mask,nclasses,device,batch=2048):
    m=IDSMLP(X.shape[1],nclasses).to(device)
    m.load_state_dict(state);m.eval();p=[]
    for start in range(0,len(X),batch):
        xb=torch.from_numpy(masked(X[start:start+batch],mask)).to(device)
        p.append(m(xb).argmax(dim=1).cpu().numpy())
    return np.concatenate(p).astype(np.int64)

def from_cm(cm):
    cm=np.asarray(cm,dtype=float)
    tp=cm.diagonal();support=cm.sum(axis=1); predicted=cm.sum(axis=0)
    rec=np.divide(tp,support,out=np.zeros_like(tp),where=support>0)
    prec=np.divide(tp,predicted,out=np.zeros_like(tp),where=predicted>0)
    f1=np.divide(2*prec*rec,prec+rec,out=np.zeros_like(tp),where=(prec+rec)>0)
    n=cm.sum();fp=predicted-tp;fn=support-tp;tn=n-tp-fp-fn
    fpr=np.divide(fp,fp+tn,out=np.zeros_like(tp),where=(fp+tn)>0)
    fnr=np.divide(fn,fn+tp,out=np.zeros_like(tp),where=(fn+tp)>0)
    return {'accuracy':float(tp.sum()/n) if n else 0.,'macro_f1':float(f1.mean()),
      'macro_precision':float(prec.mean()),'macro_recall':float(rec.mean()),
      'weighted_f1':float(np.sum(f1*support)/n) if n else 0.,
      'balanced_accuracy_fixed_inventory':float(rec.mean()),
      'per_class':{'precision':prec,'recall':rec,'f1':f1,'support':support,
                   'predicted_count':predicted,'false_positive_rate_ovr':fpr,
                   'false_negative_rate_ovr':fnr}}

def eval_one(state,X,y,mask,classes,dev):
    pp=predict(state,X,mask,classes,dev)
    cm=confusion_matrix(y,pp,labels=np.arange(classes))
    return from_cm(cm),cm,pp

def figures(out,rdf,cm,class_names):
    plt.figure(figsize=(7.4,4.4));plt.plot(rdf['round'],rdf['mean_global_val_mask_macro_f1'],marker='o',label='Mean deployed client masks')
    plt.plot(rdf['round'],rdf['global_union_macro_f1'],marker='s',label='Global union (optimistic)')
    plt.xlabel('FL round');plt.ylabel('Global validation Macro-F1');plt.ylim(0,1)
    plt.title('E7 v4 federated detection — validation only');plt.grid(alpha=.2);plt.legend()
    plt.tight_layout();plt.savefig(out/'E7_quality_by_round.png',dpi=150);plt.close()
    norm=np.asarray(cm,dtype=float);den=norm.sum(axis=1,keepdims=True)
    norm=np.divide(norm,den,out=np.zeros_like(norm),where=den>0)
    n=len(class_names);fig,ax=plt.subplots(figsize=(5.9,5.0) if n==2 else (12.5,10.7))
    im=ax.imshow(norm,vmin=0,vmax=1,cmap='Blues')
    ax.set_xticks(range(n),class_names,rotation=90,fontsize=10 if n==2 else 6)
    ax.set_yticks(range(n),class_names,fontsize=10 if n==2 else 6)
    ax.set(xlabel='Predicted label',ylabel='True label',title='E7 mean client-mask confusion: row-normalized')
    if n==2:
        for i in range(n):
            for j in range(n):ax.text(j,i,f'{norm[i,j]:.3f}',ha='center',va='center',color='black')
    fig.colorbar(im,ax=ax,fraction=.04);fig.tight_layout()
    fig.savefig(out/'E7_confusion_normalized.png',dpi=150);plt.close(fig)
    if n>2:
        fig,ax=plt.subplots(figsize=(max(8,n*.29),4.7))
        f=from_cm(cm)['per_class']['f1'];ax.bar(np.arange(n),f)
        ax.set_xticks(range(n),class_names,rotation=90,fontsize=6)
        ax.set(ylim=(0,1),ylabel='Per-class F1',title='Original unmerged attack classes')
        fig.tight_layout();fig.savefig(out/'E7_per_class_f1.png',dpi=145);plt.close(fig)

def report(args,metrics,labels,benign_id,original):
    m=metrics
    extra=''
    if args.task=='binary':
        extra=f"\n- Attack-positive false-positive rate (BENIGN→ATTACK): **{m['binary_fpr']:.5f}**.\n- Attack-positive false-negative rate (ATTACK→BENIGN): **{m['binary_fnr']:.5f}**."
    else:
        extra='\n- Per-class one-vs-rest false-positive/false-negative rates are in `E7_classwise_metrics.csv`.'
        extra+='\n- `E7_multiclass_predictions_as_binary.json` shows the diagnostic binary metrics obtained by collapsing *predicted* original attack labels, with no retraining.'
    return f'''# E7 — {args.task} / {args.method}: v4 federated validation-only study

- Seed **{args.seed}**; {args.clients} original clients; **{args.rounds}** FL rounds; **{args.epochs}** local epochs.
- Method: {'unchanged E12 original v4 bounded quality-first selector with mask-aware aggregation' if args.method=='dmsfa' else 'full-39-feature FedAvg, no feature selector and no resource cap'}.
- Class policy: original dataset has **{len(original)}** distinct source labels. Binary BENIGN is original label `{original[benign_id]}`; every *other original label* maps to ATTACK. Multiclass uses **each source label unchanged**.
- The original client TRAIN/validation rows, input scaler, and initial `fc1`/`fc2` parameters are shared between binary and multiclass for the same seed. Output head must differ (2 versus {len(original)} classes); their full initial models cannot be identical.
- A **single frozen global validation population**, not the held-out TEST, is used for all reporting. Local selection and independent certification are disjoint, split according to original labels *before binary mapping*. Global validation does not select masks or checkpoints.
- `mean_global_val_mask_macro_f1` is the unweighted mean of per-client deployed-mask scores, NOT union-mask performance. Confusion matrix averages client-mask confusion counts over the same global validation population; its derived Macro-F1 can differ from the mean of client-wise F1s.

| Final metric | Value |
|---|---:|
| Mean global-val per-client-mask Macro-F1 | {m['mean_global_val_mask_macro_f1']:.5f} |
| Mean global-val per-client-mask accuracy | {m['mean_global_val_mask_accuracy']:.5f} |
| Mean global-val per-client-mask macro precision | {m['mean_global_val_mask_macro_precision']:.5f} |
| Mean global-val per-client-mask macro recall | {m['mean_global_val_mask_macro_recall']:.5f} |
| Mean global-val per-client-mask weighted F1 | {m['mean_global_val_mask_weighted_f1']:.5f} |
| Mean global-val per-client-mask balanced accuracy (fixed class inventory) | {m['mean_global_val_mask_balanced_accuracy']:.5f} |
| Global validation union-mask Macro-F1 (optimistic reference) | {m['global_union_macro_f1']:.5f} |
| Mean independently certified local Macro-F1 | {m['mean_independent_cert_f1']:.5f} |
| Mean selected features | {m['mean_features']:.2f} |
| All-round original simulated budget violations | {m['all_round_budget_violations']} |
| All-round original absolute quality target successes | {m['all_round_quality_successes']} |
| Host execution wall seconds (not device latency) | {m['elapsed_wall_seconds']:.2f} |
{extra}

**Interpretation limits:** Binary and multiclass Macro-F1 cover *different label spaces*; their numerical values do not directly establish superiority of one intrusion detection task over the other. Full-feature FedAvg has a different selection-compute budget and may violate simulated client limits. The original v4 selector does not prove Eq18 global minimum sufficiency. No real hardware energy, wire traffic, or Fed-FeRe reproduction is claimed. **Held-out TEST was not read**.

Reproducibility: `manifest.json`, `summary.json`, `round_metrics.csv`, `client_round_metrics.csv`, `E7_classwise_metrics.csv`, `E7_confusion_mean_client_masks.csv`, `E7_confusion_normalized.png`, `E7_quality_by_round.png`.
'''

def run(args):
    if not(1<=args.min_features<=args.max_features and args.candidate_trainings>=2 and args.clients>=2 and args.epochs>0 and args.rounds>0 and 0<args.cert_fraction<1):
        raise ValueError('Invalid selector/model arguments')
    if args.task not in TASKS or args.method not in METHODS:raise ValueError('Invalid E7 arm')
    if args.max_features!=39:raise ValueError('E7 requires same original v4 39-feature input')
    seed_all(args.seed);torch.set_num_threads(args.torch_threads)
    device=torch.device('mps' if args.device in ('auto','mps') and torch.backends.mps.is_available() else 'cpu')
    if args.device=='mps' and device.type!='mps':raise RuntimeError('MPS requested but unavailable')
    tag=f'seed{args.seed}_{args.rounds}r_{args.epochs}e_cand{args.candidate_trainings}_clients{args.clients}'
    out=Path(args.output_root)/tag/args.task/args.method
    if (out/'RUN_COMPLETE.txt').exists():
        if args.resume:print('SKIP completed E7:',out,flush=True);return out
        raise FileExistsError(f'Already completed: {out}')
    if out.exists():raise FileExistsError(f'Incomplete E7 arm; refusing overwrite: {out}')
    out.mkdir(parents=True,exist_ok=False)
    (out/'RUN_INCOMPLETE.txt').write_text('Do not use results until complete.\n')
    print(f'E7 {args.task} {args.method} seed={args.seed} clients={args.clients} rounds={args.rounds} epochs={args.epochs} device={device}',flush=True)
    print('Source labels documented, TRAIN/local SELECTION/CERT/global VALIDATION only, HELD-OUT TEST untouched.',flush=True)
    start=time.perf_counter()
    names,original,labels,benign_id,clients,Xv,yv,data_sig=prepare_task(args.data_dir,args.seed,args.task,args.clients,args.cert_fraction)
    n=len(labels);d=len(names)
    if d!=39:raise ValueError(f'Expected 39 original v4 features, got {d}')
    costs=feature_costs(names)
    ranks=[feature_rank(calc_local_mi(c['X_train'],c['y_train'],args.seed+cid)) for cid,c in enumerate(clients)] if args.method=='dmsfa' else None
    seed_all(args.seed)
    model=IDSMLP(d,n).to(device)
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    input_hash=state_hash(state,['fc1.weight','fc1.bias','fc2.weight','fc2.bias'])
    conf={'time_utc':datetime.now(timezone.utc).isoformat(),'config':vars(args),'source_sha256':data_sig,
        'labels':labels,'original_multiclass_labels':original,'benign_original_id':benign_id,
        'class_mapping':{cl:('BENIGN' if i==benign_id else 'ATTACK') for i,cl in enumerate(original)} if args.task=='binary' else {cl:cl for cl in original},
        'features':names,'n_clients':len(clients),'head_outputs':n,'shared_input_hidden_init_sha256':input_hash,
        'all_initial_model_sha256':state_hash(state),'data_sources':['splits/train.csv','splits/validation.csv','clients/client_*.csv'],
        'no_test_access':True,'base_selector_sha256':sha_file(E12/'run_e12_ablation.py')}
    (out/'manifest.json').write_text(json.dumps(conf,indent=2,default=str))
    history=[];rows=[];round_rows=[];frozen={}
    final_cm=None;projected_cm=None
    for rnd in range(args.rounds):
        states=[];weights=[];masks=[];active=[]
        for cid,c in enumerate(clients):
            if args.method=='dmsfa':
                mask,update,rec=select_and_train('full',rnd,cid,c,state,ranks[cid],costs,n,device,args,frozen)
                if mask is None:raise RuntimeError(f'No v4 feasible mask for client {cid} at round {rnd+1}')
            else:
                mask=np.ones(d,dtype=bool)
                train_seed=args.seed*100000+rnd*100+cid
                update,secs=train_subset(state,c['X_train'],c['y_train'],mask,n,device,
                    args.epochs,args.batch_size,args.learning_rate,args.loss,train_seed)
                ctx=true_context(cid,rnd,args,costs)
                metrics,_,_=eval_one(update,c['X_cert'],c['y_cert'],mask,n,device)
                rec={'round':rnd+1,'client':cid,'selected_features':d,'selected_feature_cost':float(costs.sum()),
                     'certification_macro_f1':metrics['macro_f1'],'certification_accuracy':metrics['accuracy'],
                     'original_budget_violation':bool(float(costs.sum())>ctx['budget']+1e-7),
                     'absolute_quality_met':bool(metrics['macro_f1']>=ctx['target']),
                     'original_knowledge_quality_target':float(ctx['target']),
                     'original_resource_budget':float(ctx['budget']),
                     'candidate_trainings':1,'selector_seconds':0.,'full_local_training_seconds':secs}
            rec.update({'seed':args.seed,'task':args.task,'method':args.method,'training_rows':len(c['y_train']),
                        'selection_rows':len(c['y_select']),'certification_rows':len(c['y_cert'])})
            rows.append(rec);active.append(rec)
            states.append(update);weights.append(len(c['y_train']));masks.append(mask)
            history.append({'round':rnd+1,'client':cid,'indices':np.flatnonzero(mask).tolist()})
        state=(mask_aware_aggregate(states,weights,masks,state) if args.method=='dmsfa' else fedavg(states,weights))
        union=np.logical_or.reduce(masks)
        union_m,_,_=eval_one(state,Xv,yv,union,n,device)
        evals=[]; cms=[];binary_cms=[]
        for mask in masks:
            m,cm,p=eval_one(state,Xv,yv,mask,n,device)
            evals.append(m);cms.append(cm)
            if args.task=='multiclass':
                y_bin=np.where(yv==benign_id,0,1)
                pred_bin=np.where(p==benign_id,0,1)
                binary_cms.append(confusion_matrix(y_bin,pred_bin,labels=[0,1]))
        rec={'round':rnd+1,'seed':args.seed,'task':args.task,'method':args.method,
             'mean_global_val_mask_macro_f1':float(np.mean([m['macro_f1'] for m in evals])),
             'mean_global_val_mask_accuracy':float(np.mean([m['accuracy'] for m in evals])),
             'mean_global_val_mask_macro_precision':float(np.mean([m['macro_precision'] for m in evals])),
             'mean_global_val_mask_macro_recall':float(np.mean([m['macro_recall'] for m in evals])),
             'mean_global_val_mask_weighted_f1':float(np.mean([m['weighted_f1'] for m in evals])),
             'mean_global_val_mask_balanced_accuracy':float(np.mean([m['balanced_accuracy_fixed_inventory'] for m in evals])),
             'global_union_macro_f1':float(union_m['macro_f1']),
             'mean_independent_cert_f1':float(np.mean([a['certification_macro_f1'] for a in active])),
             'mean_features':float(np.mean([a['selected_features'] for a in active])),
             'resource_violations_this_round':int(sum(a['original_budget_violation'] for a in active)),
             'quality_successes_this_round':int(sum(a['absolute_quality_met'] for a in active)),
             'active_clients':len(active)}
        round_rows.append(rec)
        final_cm=np.mean(np.stack(cms).astype(float),axis=0)
        if binary_cms:projected_cm=np.mean(np.stack(binary_cms).astype(float),axis=0)
        pd.DataFrame(rows).to_csv(out/'client_round_metrics.csv',index=False)
        pd.DataFrame(round_rows).to_csv(out/'round_metrics.csv',index=False)
        (out/'mask_history.json').write_text(json.dumps(history,indent=2))
        print(f"  round {rnd+1}/{args.rounds}: global-mask Macro-F1={rec['mean_global_val_mask_macro_f1']:.5f} union={rec['global_union_macro_f1']:.5f} cert={rec['mean_independent_cert_f1']:.5f} features={rec['mean_features']:.2f} quality={rec['quality_successes_this_round']}/{len(active)} budget_violations={rec['resource_violations_this_round']}",flush=True)
    torch.save(state,out/'final_model.pt')
    assert final_cm is not None
    per=from_cm(final_cm)['per_class']
    perdf=pd.DataFrame({'label':labels,**{k:v for k,v in per.items()}})
    perdf.to_csv(out/'E7_classwise_metrics.csv',index=False)
    pd.DataFrame(final_cm,index=labels,columns=labels).to_csv(out/'E7_confusion_mean_client_masks.csv')
    figures(out,pd.DataFrame(round_rows),final_cm,labels)
    summary=dict(round_rows[-1])
    summary.update(all_round_budget_violations=int(sum(r['resource_violations_this_round'] for r in round_rows)),
                   all_round_quality_successes=int(sum(r['quality_successes_this_round'] for r in round_rows)),
                   elapsed_wall_seconds=float(time.perf_counter()-start),
                   task=args.task,method=args.method,seed=args.seed,labels=labels,
                   shared_input_hidden_init_sha256=input_hash,source_sha256=data_sig,
                   complete=True,no_test_access=True)
    if args.task=='binary':
        summary['binary_fpr']=float(per['false_positive_rate_ovr'][1])
        summary['binary_fnr']=float(per['false_negative_rate_ovr'][1])
        # mean-client-mask FPR and FNR derived from averaged confusion; not per-client average of rates.
    if args.task=='multiclass' and projected_cm is not None:
        proj=from_cm(projected_cm)
        projected={'accuracy':proj['accuracy'],'macro_f1':proj['macro_f1'],
                   'attack_fpr':float(proj['per_class']['false_positive_rate_ovr'][1]),
                   'attack_fnr':float(proj['per_class']['false_negative_rate_ovr'][1]),
                   'interpretation':'Mean client-mask confusion after collapsing ORIGINAL multiclass labels. Not separately binary-trained.'}
        (out/'E7_multiclass_predictions_as_binary.json').write_text(json.dumps(projected,indent=2))
        summary['projected_binary_from_multiclass_macro_f1']=projected['macro_f1']
    (out/'summary.json').write_text(json.dumps(summary,indent=2,default=str))
    (out/'E7_FEDERATED_REPORT.md').write_text(report(args,summary,labels,benign_id,original))
    (out/'RUN_INCOMPLETE.txt').unlink()
    (out/'RUN_COMPLETE.txt').write_text('E7 validation-only complete. TEST not read.\n')
    print(f"COMPLETE E7 {args.task}/{args.method}: mean mask F1={summary['mean_global_val_mask_macro_f1']:.5f}; report {out/'E7_FEDERATED_REPORT.md'}",flush=True)
    return out

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=TASKS,required=True)
    p.add_argument('--method',choices=METHODS,required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--candidate-trainings',type=int,default=12)
    p.add_argument('--candidate-batch',type=int,default=3)
    p.add_argument('--max-additions',type=int,default=16)
    p.add_argument('--max-swaps',type=int,default=2)
    p.add_argument('--starting-features',type=int,default=23)
    p.add_argument('--min-features',type=int,default=6)
    p.add_argument('--max-features',type=int,default=39)
    p.add_argument('--quality-min',type=float,default=.5)
    p.add_argument('--quality-max',type=float,default=.7)
    p.add_argument('--qf-w-cost',type=float,default=.005)
    p.add_argument('--qf-w-deficit',type=float,default=.75)
    p.add_argument('--soft-eps-low',type=float,default=.01)
    p.add_argument('--soft-eps-high',type=float,default=.04)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--learning-rate',type=float,default=.001)
    p.add_argument('--cert-fraction',type=float,default=.5)
    p.add_argument('--loss',choices=['standard','balanced'],default='balanced')
    p.add_argument('--clients',type=int,default=10)
    p.add_argument('--data-dir',default=str(PROJECT/'data/processed'))
    p.add_argument('--output-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_07/Results/BinaryMulticlass_v4'))
    p.add_argument('--device',choices=['auto','mps','cpu'],default='auto')
    p.add_argument('--torch-threads',type=int,default=2)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args(argv)
    return run(args)

if __name__=='__main__':main()
