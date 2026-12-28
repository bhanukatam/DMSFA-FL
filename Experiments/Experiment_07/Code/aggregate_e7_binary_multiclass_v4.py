#!/usr/bin/env python3
"""Aggregate only fully matched E7 binary/multiclass DMSFA and full FedAvg runs.

Caution: different output label spaces => macro-F1 not directly comparable across tasks.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
TASKS=('binary','multiclass');METHODS=('dmsfa','full_fedavg');SEEDS=(42,123,456,789,2026)
FIELDS=('mean_global_val_mask_macro_f1','mean_global_val_mask_accuracy',
        'mean_global_val_mask_macro_precision','mean_global_val_mask_macro_recall',
        'mean_global_val_mask_weighted_f1','mean_global_val_mask_balanced_accuracy',
        'mean_independent_cert_f1','mean_features','elapsed_wall_seconds')

def ci_of(x):
    x=np.asarray(x,dtype=float)
    if len(x)<2:return 'not estimable (n<2)'
    se=x.std(ddof=1)/np.sqrt(len(x));critical=t.ppf(.975,len(x)-1)
    return f'[{x.mean()-critical*se:+.5f}, {x.mean()+critical*se:+.5f}]'

def summarize(root,rounds,epochs,candidates,clients,seeds,output):
    root=Path(root);out=Path(output);out.mkdir(parents=True,exist_ok=True)
    complete=[];missing=[];class_rows=[];label_inventory={}
    for seed in seeds:
        tag=f'seed{seed}_{rounds}r_{epochs}e_cand{candidates}_clients{clients}'
        arms={}
        for task in TASKS:
            for method in METHODS:
                folder=root/tag/task/method
                if not (folder/'RUN_COMPLETE.txt').exists() or not (folder/'summary.json').is_file() or not (folder/'manifest.json').is_file():
                    missing.append({'seed':seed,'task':task,'method':method,'path':str(folder)})
                    continue
                summary=json.loads((folder/'summary.json').read_text())
                man=json.loads((folder/'manifest.json').read_text())
                if not summary.get('complete') or not summary.get('no_test_access'):
                    raise ValueError(f'Unverified completed arm: {folder}')
                cfg=man['config']
                expected={'task':task,'method':method,'seed':seed,'rounds':rounds,'epochs':epochs,
                          'candidate_trainings':candidates,'clients':clients}
                if any(cfg.get(k)!=v for k,v in expected.items()):raise ValueError(f'Protocol mismatch in {folder}')
                if not (folder/'E7_classwise_metrics.csv').is_file():raise ValueError(f'Missing class evidence: {folder}')
                arms[(task,method)]={'summary':summary,'manifest':man,'folder':folder}
        if len(arms)!=4:continue
        # Both distinct heads must see identical rows, original label inventory,
        # fitted scaler, original client partition and same fc1/fc2 initialization.
        reference=next(iter(arms.values()))
        checked_args=('rounds','epochs','candidate_trainings','clients','batch_size','learning_rate',
                      'cert_fraction','loss','device','quality_min','quality_max')
        for a in arms.values():
            if a['manifest']['source_sha256']!=reference['manifest']['source_sha256']:
                raise ValueError(f'Source CSV/scaler mismatch for seed {seed}')
            if a['manifest']['shared_input_hidden_init_sha256']!=reference['manifest']['shared_input_hidden_init_sha256']:
                raise ValueError(f'Shared input/hidden initializer mismatch seed {seed}')
            if a['manifest']['original_multiclass_labels']!=reference['manifest']['original_multiclass_labels']:
                raise ValueError(f'Original source class labels mismatch seed {seed}')
            if any(a['manifest']['config'][k]!=reference['manifest']['config'][k] for k in checked_args):
                raise ValueError(f'Protocol mismatch for seed {seed}')
            if a['manifest']['head_outputs']!=(2 if a['manifest']['config']['task']=='binary' else len(a['manifest']['original_multiclass_labels'])):
                raise ValueError('Incorrect task head dimensions')
        row={'seed':seed}
        for task in TASKS:
            for method in METHODS:
                key=f'{task}_{method}';a=arms[(task,method)]
                for met in FIELDS:row[f'{key}_{met}']=float(a['summary'][met])
                row[f'{key}_all_round_budget_violations']=int(a['summary']['all_round_budget_violations'])
                row[f'{key}_all_round_quality_successes']=int(a['summary']['all_round_quality_successes'])
                if task=='binary':
                    row[f'{key}_binary_fpr']=a['summary']['binary_fpr']
                    row[f'{key}_binary_fnr']=a['summary']['binary_fnr']
                if task=='multiclass':
                    row[f'{key}_projected_binary_from_multiclass_macro_f1']=a['summary']['projected_binary_from_multiclass_macro_f1']
                cf=pd.read_csv(a['folder']/'E7_classwise_metrics.csv')
                cf['seed']=seed;cf['task']=task;cf['method']=method
                class_rows.append(cf)
                label_inventory[task]=a['manifest']['labels']
        for task in TASKS:
            row[f'{task}_delta_dmsfa_minus_fullFedAvg_f1']=(
              row[f'{task}_dmsfa_mean_global_val_mask_macro_f1']-row[f'{task}_full_fedavg_mean_global_val_mask_macro_f1'])
        complete.append(row)
    df=pd.DataFrame(complete);df.to_csv(out/'E7_matched_seed_arms.csv',index=False)
    cls=pd.concat(class_rows,ignore_index=True) if class_rows else pd.DataFrame()
    cls.to_csv(out/'E7_per_class_by_seed.csv',index=False)
    lines=['# E7 — binary and original multiclass, v4 vs full-feature FedAvg (VALIDATION ONLY)','',
           f'- Requested seeds: `{list(seeds)}`; **complete four-arm groups {len(complete)}/{len(seeds)}**.',
           f'- Missing arms: `{json.dumps(missing)}`.','',
           '- Methods: `dmsfa` uses the **unchanged E12 v4** selector and mask-aware aggregation; `full_fedavg` uses all 39 inputs, no selector, ordinary FedAvg, and may violate simulated client caps.',
           '- Binary: `BENIGN` versus `ATTACK` (all other original source labels). Multiclass: original source labels, no grouping or merging.',
           '- Exact same original client train/validation split, fitted scaler and shared input/hidden initialization across tasks and methods within each seed; binary 2-output and multiclass original-class output heads are necessarily different.',
           '- **Never directly compare binary and multiclass Macro-F1 as an effect size:** they solve different tasks.',
           '- Macro-F1 is the unweighted mean of fixed-global-validation per-client-mask Macro-F1, with a fixed complete class inventory for each task. Union-mask metrics are not primary.',
           '',
           '| Task | Method | Mean mask Macro-F1 | Seed SD | Accuracy | Macro precision | Macro recall | Weighted F1 | Balanced accuracy | Mean features | Host wall time (s) | Budget violations | Quality successes |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    if len(df):
        for task in TASKS:
            for method in METHODS:
                key=f'{task}_{method}'
                mean=lambda k:float(df[f'{key}_{k}'].mean())
                lines.append(f'| {task} | {method} | {mean("mean_global_val_mask_macro_f1"):.5f} | {float(df[f"{key}_mean_global_val_mask_macro_f1"].std(ddof=1)):.5f} ' if len(df)>1 else f'| {task} | {method} | {mean("mean_global_val_mask_macro_f1"):.5f} | — ')
                # append remaining columns to just-generated row
                lines[-1]+=f'| {mean("mean_global_val_mask_accuracy"):.5f} | {mean("mean_global_val_mask_macro_precision"):.5f} | {mean("mean_global_val_mask_macro_recall"):.5f} | {mean("mean_global_val_mask_weighted_f1"):.5f} | {mean("mean_global_val_mask_balanced_accuracy"):.5f} | {mean("mean_features"):.2f} | {mean("elapsed_wall_seconds"):.2f} | {int(df[f"{key}_all_round_budget_violations"].sum())} | {int(df[f"{key}_all_round_quality_successes"].sum())} |'
        lines.extend(['','## Within-task paired comparisons','',
                      '| Task | DMSFA − full-feature FedAvg Macro-F1 | Exploratory paired 95% CI |',
                      '|---|---:|---|'])
        for task in TASKS:
            dif=df[f'{task}_delta_dmsfa_minus_fullFedAvg_f1'].to_numpy(dtype=float)
            lines.append(f'| {task} | {dif.mean():+.5f} | {ci_of(dif)} |')
        lines.extend(['','## Binary detection errors','',
          '| Method | False-positive rate (benign mistaken for attack) | False-negative rate (attacks missed as benign) |',
          '|---|---:|---:|'])
        for method in METHODS:
            lines.append(f'| {method} | {df[f"binary_{method}_binary_fpr"].mean():.5f} | {df[f"binary_{method}_binary_fnr"].mean():.5f} |')
        if not cls.empty:
            agg=cls.groupby(['task','method','label'],as_index=False).agg(
                mean_recall=('recall','mean'),mean_f1=('f1','mean'),mean_precision=('precision','mean'),mean_support=('support','mean'))
            agg.to_csv(out/'E7_per_class_mean_across_seeds.csv',index=False)
            attack=agg[(agg.task=='multiclass')&(agg.method=='dmsfa')&(agg.label.str.upper()!='BENIGN')&(agg.mean_support>0)]
            attack=attack.sort_values('mean_recall').head(8)
            lines.extend(['','## Lowest-recall original multiclass attack labels (DMSFA, exploratory)','',
             '| Original attack label | Mean recall | Mean F1 | Mean global-validation support |','|---|---:|---:|---:|'])
            for _,r in attack.iterrows():lines.append(f'| `{r.label}` | {r.mean_recall:.5f} | {r.mean_f1:.5f} | {r.mean_support:.1f} |')
            mc=agg[(agg.task=='multiclass')&(agg.method=='dmsfa')]
            if not mc.empty:
                fig,ax=plt.subplots(figsize=(max(9,len(mc)*.30),5.1))
                ax.bar(np.arange(len(mc)),mc.mean_f1)
                ax.set_xticks(np.arange(len(mc)),mc.label,rotation=90,fontsize=6)
                ax.set(xlabel='Original attack / benign class',ylabel='Mean per-class F1 over matched seeds',title='E7 — original multiclass detection (DMSFA)')
                ax.set_ylim(0,1);fig.tight_layout();fig.savefig(out/'E7_multiclass_per_class_mean_f1.png',dpi=155);plt.close(fig)
        plot_labels=[f'{task} {method}' for task in TASKS for method in METHODS]
        plot_mean=[df[f'{task}_{method}_mean_global_val_mask_macro_f1'].mean() for task in TASKS for method in METHODS]
        fig,ax=plt.subplots(figsize=(8.7,4.7));ax.bar(plot_labels,plot_mean)
        ax.set(ylim=(0,1),ylabel='Task-specific mean deployed-mask Macro-F1',title='E7 — do not compare different class inventories directly')
        fig.tight_layout();fig.savefig(out/'E7_four_arm_summary.png',dpi=150);plt.close(fig)
    lines.extend(['',
        '**Critical controls:** Labels are mapped only after original-class local validation is split into disjoint selection and certification data. No held-out TEST data is read. Global validation is reporting only, not hyperparameter tuning or model selection.',
        '**Limitations:** Binary and multiclass have different objective/loss/head dimensions. Full-feature FedAvg avoids costly feature-selection search and is not resource-feasible by design. This is not a Fed-FeRe comparison, original Eq18 proof, physical resource saving, or final held-out TEST claim.',
        '**Do not claim the five-seed study complete unless all requested four-arm seed groups are present and verified.**',''])
    (out/'E7_FIVESEED_REPORT.md').write_text('\n'.join(lines))
    print(f'E7 complete four-arm groups {len(complete)}/{len(seeds)} missing arms={len(missing)}; report {out/"E7_FIVESEED_REPORT.md"}',flush=True)
    if len(df):
        print(df[['seed','binary_dmsfa_mean_global_val_mask_macro_f1','binary_full_fedavg_mean_global_val_mask_macro_f1','multiclass_dmsfa_mean_global_val_mask_macro_f1','multiclass_full_fedavg_mean_global_val_mask_macro_f1']].to_string(index=False),flush=True)
    return len(complete)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='DMSFA_Experiments/Experiment_07/Results/BinaryMulticlass_v4')
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--candidate-trainings',type=int,default=12)
    p.add_argument('--clients',type=int,default=10)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--output',default='DMSFA_Experiments/Experiment_07/Results/BinaryMulticlass_v4/Aggregate_5Seeds')
    a=p.parse_args(argv)
    return summarize(a.root,a.rounds,a.epochs,a.candidate_trainings,a.clients,a.seeds,a.output)
if __name__=='__main__':main()
