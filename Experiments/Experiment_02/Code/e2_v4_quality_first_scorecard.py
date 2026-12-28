#!/usr/bin/env python3
"""Validation-only E2 scorecard, independent client certification is primary.

Usage: python e2_v4_quality_first_scorecard.py --results <completed run folder>
Never opens held-out test CSV or re-trains models.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def generate(run_dir, report_dir=None):
    run_dir=Path(run_dir)
    if not (run_dir/'RUN_COMPLETE.txt').is_file():
        raise FileNotFoundError(f'No completed run at {run_dir}')
    manifest=json.loads((run_dir/'manifest.json').read_text())
    if manifest['config']['experiment']!='E2':
        raise ValueError('E2 scorecard requires an E2 run')
    if manifest['test_data_accessed'] is not False:
        raise ValueError('Manifest does not certify test-data exclusion')
    summary=pd.read_csv(run_dir/'final_validation_summary.csv')
    clients=pd.read_csv(run_dir/'client_round_metrics.csv')
    final_round=int(manifest['config']['rounds'])
    last=clients[clients['round']==final_round].copy()
    if last.empty:raise ValueError('Missing final-round independent certification rows')
    required={'Full-Feature','FFS','BFE','GA','Mutual Information','Random Forest Importance',
              'DMSFA-FL-Revised','DMSFA-FL-QualityFirst'}
    if not required.issubset(set(summary.method)):
        raise ValueError('Run is missing E2 baselines or quality-first pair')
    output=[]
    for _,r in summary.iterrows():
        m=r['method'];loc=last[last.method==m]
        if loc.empty:raise ValueError(f'Missing certification for {m}')
        f1=pd.to_numeric(loc.certification_local_macro_f1,errors='raise')
        if not np.isfinite(f1).all():raise ValueError('Nonfinite certification scores')
        abs_success=pd.to_numeric(loc.get('quality_target_met',pd.Series(dtype='float64')),
                                  errors='coerce')
        output.append({'method':m,'global_union_macro_f1':float(r.global_union_macro_f1),
          'global_mean_of_masks_macro_f1':float(r.global_report_mean_client_mask_macro_f1),
          'mean_independent_local_certification_macro_f1':float(f1.mean()),
          'min_independent_local_certification_macro_f1':float(f1.min()),
          'mean_client_features':float(r.mean_client_features),
          'global_union_features':int(r.union_features),
          'local_certified_absolute_quality_success':int(abs_success.sum()) if m.startswith('DMSFA') else None,
          'local_certification_client_count':len(loc)})
    df=pd.DataFrame(output)
    method_names=['FFS','BFE','GA','Mutual Information','Random Forest Importance']
    fixed=df[df.method.isin(method_names)]
    best=fixed.loc[fixed['mean_independent_local_certification_macro_f1'].idxmax()]
    new=df.loc[df.method=='DMSFA-FL-QualityFirst'].iloc[0]
    prev=df.loc[df.method=='DMSFA-FL-Revised'].iloc[0]
    full=df.loc[df.method=='Full-Feature'].iloc[0]
    def rel(a,b):return float((a/b-1)*100) if b>0 else float('nan')
    gain=rel(new['mean_independent_local_certification_macro_f1'],
             best['mean_independent_local_certification_macro_f1'])
    within_budget=abs(float(new.mean_client_features)-float(best.mean_client_features))<=1.0
    guard=bool(new['min_independent_local_certification_macro_f1']>=
               best['min_independent_local_certification_macro_f1'])
    abs_succ=int(new.local_certified_absolute_quality_success)
    target_met=bool(gain>=10 and within_budget and guard and abs_succ==int(new.local_certification_client_count))
    report_dir=Path(report_dir) if report_dir is not None else run_dir/'Scorecard'
    report_dir.mkdir(parents=True,exist_ok=True)
    df.to_csv(report_dir/'e2_v4_validation_scorecard.csv',index=False)
    text=[
       '# E2 v4 Quality-First — exploratory validation scorecard',
       '',f'Run: `{run_dir}`',
       'Data: CICIoT2023 *if supplied by the experiment runner*. This report simply reads its existing validation outputs.',
       'Metric priority: independent client-local certification Macro-F1, then feature budget.',
       '', '| ' + ' | '.join(df.columns) + ' |',
       '| ' + ' | '.join(['---']*len(df.columns)) + ' |',
       *['| '+' | '.join(str(round(float(v),5)) if isinstance(v,(float,np.floating)) and np.isfinite(v) else str(v) for v in row) + ' |' for row in df.itertuples(index=False,name=None)],
       '',
       f'- Strongest fixed-K certification baseline: **{best.method}**',
       f'- Quality-first vs that baseline: **{gain:+.2f}%** relative local-certification Macro-F1.',
       f'- Quality-first vs previous v3: **{rel(new.mean_independent_local_certification_macro_f1,prev.mean_independent_local_certification_macro_f1):+.2f}%**.',
       f'- Quality-first vs Full-Feature: **{rel(new.mean_independent_local_certification_macro_f1,full.mean_independent_local_certification_macro_f1):+.2f}%**.',
       f'- Near matched feature count (within 1): **{within_budget}**',
       f'- Worst-client guard against strongest baseline: **{guard}**',
       f'- Absolute Eq(18) certified successes: **{abs_succ}/{int(new.local_certification_client_count)}**',
       f'- All 10% target guardrails met: **{target_met}**',
       '', '## Limitations',
       '- Single seed and exploratory validation; no statistical superiority claim.',
       '- Bounded FFS/BFE/GA searches; no exhaustive global feature optimum.',
       '- v4 is a revised quality-first objective and not the original Eq(18).',
       '- Virtual resource budgets are not measured physical CPU, RAM, energy or bandwidth.',
       '- The held-out test set is not accessed by this report or the runner.',
       '- Do not infer IEEE acceptance or claim >=10% improvement unless measured and confirmed across seeds.',
    ]
    (report_dir/'e2_v4_validation_report.md').write_text('\n'.join(text)+'\n')
    print('\n===== E2 V4 QUALITY-FIRST FAIRNESS SCORECARD =====')
    print(df[['method','global_union_macro_f1','mean_independent_local_certification_macro_f1','mean_client_features','global_union_features']].round(5).to_string(index=False))
    print(f'Best fixed-K cert baseline: {best.method}')
    print(f'v4 vs fixed-K baseline: {gain:+.2f}% relative certification Macro-F1')
    print(f'v4 vs v3 revised: {rel(new.mean_independent_local_certification_macro_f1,prev.mean_independent_local_certification_macro_f1):+.2f}%')
    print(f'Budget-match <=1 feature: {within_budget}; worst-client guard: {guard}; absolute quality success: {abs_succ}/{int(new.local_certification_client_count)}')
    print(f'10% target with guards: {"ACHIEVED IN THIS VALIDATION" if target_met else "NOT ACHIEVED"}')
    print(f'Saved CSV and markdown: {report_dir}')
    print('NO TEST DATA ACCESSED. VALIDATION ONLY.')
    return df,target_met


def main():
    p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--reports')
    args=p.parse_args();generate(args.results,args.reports)

if __name__=='__main__':main()
