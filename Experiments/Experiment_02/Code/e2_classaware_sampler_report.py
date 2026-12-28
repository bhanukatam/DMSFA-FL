#!/usr/bin/env python3
"""Read existing completed validation-only E2 class-aware pilot outputs.
No model training, no dataset access, no access to TEST.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

METHODS=['Full-Feature','RF-ResourceMatched','DMSFA-FL-QualityFirst']

def load(path,expected_loss):
    path=Path(path)
    if not (path/'RUN_COMPLETE.txt').exists():
        raise ValueError(f'Experiment is not complete: {path}')
    manifest=json.loads((path/'manifest.json').read_text())
    c=manifest['config']
    if manifest.get('test_data_accessed') is not False or c['loss']!=expected_loss or not c['class_aware_only']:
        raise ValueError(f'Unexpected run type or loss in {path}')
    summary=pd.read_csv(path/'final_validation_summary.csv')
    clients=pd.read_csv(path/'client_round_metrics.csv')
    cm=pd.read_csv(path/'final_client_class_counts.csv')
    if set(summary.method)!=set(METHODS):
        raise ValueError('Missing pilot method')
    if len(cm)==0:raise ValueError('Empty class count file')
    for method in METHODS:
        x=clients[(clients.method==method)&(clients['round']==c['rounds'])]
        if len(x)!=manifest['client_count'] or x.certification_local_macro_f1.isna().any():
            raise ValueError(f'Incomplete certification for {method}')
    return c,manifest,summary,clients,cm

def report(balanced_path,sampler_path,outdir):
    ac,am,asumm,aclients,acm=load(balanced_path,'balanced')
    bc,bm,bsumm,bclients,bcm=load(sampler_path,'sqrt_sampler')
    comparable=['seed','rounds','epochs','batch_size','learning_rate','clients_limit',
     'validation_fraction','min_features','max_features','qmin','qmax',
     'starting_features','max_candidate_trainings','candidate_batch',
     'baseline_features','rf_trees','rf_max_depth','rf_min_leaf','ranking_scope','local_cert_fraction']
    mismatch=[k for k in comparable if ac.get(k)!=bc.get(k)]
    if mismatch:raise ValueError(f'Run settings differ unexpectedly: {mismatch}')
    if am['feature_names']!=bm['feature_names'] or am['label_names']!=bm['label_names']:
        raise ValueError('Class/feature schemas differ')
    rows=[]
    for loss,summary,clients in [('balanced',asumm,aclients),('sqrt_sampler',bsumm,bclients)]:
        final=clients[clients['round']==ac['rounds']]
        for method in METHODS:
            x=final[final.method==method]
            s=summary[summary.method==method].iloc[0]
            rows.append(dict(loss=loss,method=method,
                 independent_cert_macro_f1=float(x.certification_local_macro_f1.mean()),
                 worst_client_macro_f1=float(x.certification_local_macro_f1.min()),
                 global_union_macro_f1=float(s.global_union_macro_f1),
                 mean_client_features=float(s.mean_client_features),
                 union_features=int(s.union_features),
                 absolute_quality_success_count=s.quality_success_count))
    results=pd.DataFrame(rows)
    class_counts=pd.concat([acm,bcm],ignore_index=True)
    # Pool the client-local contingency counts. Class-wise recall/F1 are support-weighted.
    sums=(class_counts.groupby(['loss','method','class_id','class_name'],as_index=False)
        [['tp','support','predicted_total','false_negative','false_positive']].sum())
    sums['recall']=np.where(sums.support>0,sums.tp/sums.support,np.nan)
    sums['precision']=np.where(sums.predicted_total>0,sums.tp/sums.predicted_total,np.nan)
    sums['f1']=np.where(2*sums.tp+sums.false_positive+sums.false_negative>0,
        2*sums.tp/(2*sums.tp+sums.false_positive+sums.false_negative),np.nan)
    comparison=[]
    for method in METHODS:
        a=results[(results.loss=='balanced')&(results.method==method)].iloc[0]
        b=results[(results.loss=='sqrt_sampler')&(results.method==method)].iloc[0]
        comparison.append(dict(method=method,
           balanced_cert_f1=a.independent_cert_macro_f1,
           sampler_cert_f1=b.independent_cert_macro_f1,
           sampler_minus_balanced=b.independent_cert_macro_f1-a.independent_cert_macro_f1,
           relative_improvement_percent=100*(b.independent_cert_macro_f1/a.independent_cert_macro_f1-1),
           balanced_worst=a.worst_client_macro_f1,sampler_worst=b.worst_client_macro_f1,
           balanced_features=a.mean_client_features,sampler_features=b.mean_client_features,
           balanced_union=a.union_features,sampler_union=b.union_features))
    changes=pd.DataFrame(comparison)
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    results.to_csv(out/'method_summary.csv',index=False)
    changes.to_csv(out/'paired_sampling_changes.csv',index=False)
    sums.to_csv(out/'classwise_certification.csv',index=False)
    v4=sums[sums.method=='DMSFA-FL-QualityFirst']
    a=v4[v4.loss=='balanced'].set_index('class_id')
    b=v4[v4.loss=='sqrt_sampler'].set_index('class_id')
    perclass=a[['class_name','support','recall','f1']].rename(columns={'support':'balanced_support','recall':'balanced_recall','f1':'balanced_f1'}).join(
        b[['support','recall','f1']].rename(columns={'support':'sampler_support','recall':'sampler_recall','f1':'sampler_f1'}))
    perclass['recall_gain']=perclass.sampler_recall-perclass.balanced_recall
    perclass['f1_gain']=perclass.sampler_f1-perclass.balanced_f1
    perclass.to_csv(out/'dmsfa_class_deltas.csv')
    eligible=perclass[(perclass.balanced_support>=10)&(perclass.sampler_support>=10)]
    if eligible.empty: eligible=perclass.dropna(subset=['recall_gain'])
    problems=eligible.sort_values('balanced_recall').head(8)
    gains=eligible.sort_values('recall_gain',ascending=False).head(8)
    losses=eligible.sort_values('recall_gain').head(8)
    report_lines=['# E2 Class-Aware Sampling Pilot — validation-only, paired seed',
       '',f'Balanced: `{balanced_path}`',f'Sampler: `{sampler_path}`',
       '',f'Seed {ac["seed"]}, rounds {ac["rounds"]}, epochs {ac["epochs"]}, clients {am["client_count"]}.',
       'Same training protocol for all three methods. Alternative uses client-TRAIN-only inverse-sqrt frequency sampling with standard CE; balanced CE is the control.',
       'Primary metric: independent mean client-local certification Macro-F1 (client update models).',
       '', '## Paired method results', '',changes.round(5).to_string(index=False),
       '', '## Lowest balanced-loss class recalls (classes with >=10 pooled support)',
       '',problems.round(4).to_string(),
       '', '## Largest sampler recall gains', '',gains.round(4).to_string(),
       '', '## Largest sampler recall declines', '',losses.round(4).to_string(),
       '', '## Interpretation rules',
       '- If sampling also helps Full-Feature and RF, it is a general training improvement, not proof of better feature allocation.',
       '- A single short pilot is not evidence of significance or 10% improvement.',
       '- Use worst-client result and resource constraints, not just global-union Macro-F1.',
       '- Per-class pooled confusion F1 differs from mean client Macro-F1; do not substitute one for the other.',
       '- These are local certification predictions generated during client training, not held-out test.',
       '- Absolute Eq. (18) requirements still must be independently checked.',
       '- Repeated tuning on validation/certification can lead to overfitting; reserve final TEST for one locked configuration.',
       '- Virtual client resources are simulated, not physical measurements.','']
    (out/'E2_CLASS_AWARE_SAMPLER_REPORT.md').write_text('\n'.join(report_lines))
    print('\n===== E2 CLASS-AWARE PAIRED CERTIFICATION =====')
    print(changes.round(5).to_string(index=False))
    print('\n===== WEAKEST DMSFA CLASSES UNDER BALANCED LOSS =====')
    print(problems[['class_name','balanced_support','balanced_recall','sampler_recall','recall_gain']].round(4).to_string())
    print('\nSaved:',out/'E2_CLASS_AWARE_SAMPLER_REPORT.md')
    print('VALIDATION ONLY. No held-out TEST data accessed by report or runners.')
    return changes,perclass

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--balanced',required=True)
    p.add_argument('--sampler',required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args();report(a.balanced,a.sampler,a.out)
