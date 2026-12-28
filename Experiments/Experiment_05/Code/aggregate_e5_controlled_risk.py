#!/usr/bin/env python3
"""Aggregate five completed E5 v4 controlled-risk sensitivity runs (no training)."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output-root',default='DMSFA_Experiments/Experiment_05/Results/ControlledRisk_v4')
    p.add_argument('--seeds',nargs='+',type=int,default=[42,123,456,789,2026])
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--candidate-trainings',type=int,default=12)
    args=p.parse_args();root=Path(args.output_root)
    found=[];missing=[];allrows=[];change=[]
    for seed in args.seeds:
        r=root/f'seed{seed}_r1_{args.epochs}e_cand{args.candidate_trainings}'
        if not (r/'RUN_COMPLETE.txt').exists():
            missing.append(seed);continue
        s=json.loads((r/'summary.json').read_text());found.append(s)
        df=pd.read_csv(r/'client_risk_metrics.csv');allrows.append(df)
        change.append({'seed':seed,'mask_changes':s['mask_changes'],'mask_transitions':s['mask_transitions']})
    if not found:
        raise SystemExit('No complete seeds. Run the seed42 pilot first.')
    joined=pd.concat(allrows,ignore_index=True)
    agg=joined.groupby('risk').agg(seeds=('seed','nunique'),client_cases=('client','count'),
      mean_features=('selected_features','mean'),
      mean_cert_macro_f1=('certification_macro_f1','mean'),
      quality_successes=('absolute_quality_met','sum'),
      resource_violations=('resource_violation','sum'),
      mean_target=('required_quality','mean')).reset_index()
    dest=root/'Aggregate_Risk_5Seeds';dest.mkdir(exist_ok=True)
    agg.to_csv(dest/'risk_5seed_summary.csv',index=False)
    pd.DataFrame(change).to_csv(dest/'mask_changes_by_seed.csv',index=False)
    content=['# E5 controlled-risk study — aggregation','',
      f'Complete seeds: **{len(found)}/{len(args.seeds)}** — {sorted(s["seed"] for s in found)}',
      f'Missing seeds: **{missing}**','',
      '| Supplied risk | Target | Client cases | Mean features | Client certification Macro-F1 | Target successes | Budget violations |',
      '|---:|---:|---:|---:|---:|---:|---:|']
    for x in agg.to_dict('records'):
        content.append(f'| {x["risk"]:.1f} | {x["mean_target"]:.2f} | {int(x["client_cases"])} | {x["mean_features"]:.2f} | {x["mean_cert_macro_f1"]:.5f} | {int(x["quality_successes"])} | {int(x["resource_violations"])} |')
    changed=sum(s['mask_changes'] for s in found);total=sum(s['mask_transitions'] for s in found)
    content += ['',f'Mask transitions changed: **{changed}/{total}**.',
      'Fixed initial global model, single local training snapshot, no federation aggregation.',
      'No held-out TEST use. Supplied risk is not a trained risk estimator.',
      'This experiment does not prove original Eq18 minimum sufficient quality or original Fig-1 risk estimator.',
      'Five-seed report should only be called complete if all requested seeds are complete.','']
    report=dest/'E5_FIVESEED_REPORT.md';report.write_text('\n'.join(content))
    print(agg.to_string(index=False));print(f'Complete seeds {len(found)}/{len(args.seeds)}; mask changes {changed}/{total}; report {report}')

if __name__=='__main__':main()
