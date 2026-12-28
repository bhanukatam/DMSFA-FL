#!/usr/bin/env python3
"""E2 auxiliary, read-only fairness report for existing completed results."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

METHODS=('Random Forest Importance','RF-ResourceMatched','DMSFA-FL-Revised','DMSFA-FL-QualityFirst')

def report(root):
    root=Path(root)
    if not (root/'RUN_COMPLETE.txt').exists():raise ValueError('Incomplete run')
    manifest=json.loads((root/'manifest.json').read_text())
    if manifest.get('test_data_accessed') is not False:raise ValueError('Manifest did not confirm test exclusion')
    clients=pd.read_csv(root/'client_round_metrics.csv')
    summary=pd.read_csv(root/'final_validation_summary.csv')
    rnd=int(manifest['config']['rounds'])
    last=clients[clients['round']==rnd].copy()
    if not set(METHODS).issubset(set(last.method)):raise ValueError('Missing one or more required methods')
    rows=[];per_client=[]
    for method in METHODS:
        x=last[last.method==method].sort_values('client')
        if len(x)!=10:
            print(f'CAUTION: Only {len(x)} clients in {method}. This is a smoke/partial run, not a full E2 result.')
        f=pd.to_numeric(x.certification_local_macro_f1,errors='raise')
        if not np.isfinite(f).all():raise ValueError('Invalid certification F1')
        s=summary[summary.method==method].iloc[-1]
        rows.append(dict(method=method,cert_local_f1=float(f.mean()),worst_client_f1=float(f.min()),
           global_union_f1=float(s.global_union_macro_f1),avg_client_features=float(s.mean_client_features),
           union_features=int(s.union_features)))
        for _,r in x.iterrows():
            per_client.append(dict(client=int(r.client),method=method,cert_local_f1=float(r.certification_local_macro_f1),
              selected_features=int(r.selected_features),feature_cost=r.get('feature_cost'),
              feature_budget=r.get('feature_budget'),resource_feasible=r.get('resource_feasible')))
    grid=pd.DataFrame(rows);details=pd.DataFrame(per_client)
    constrained=details[details.method.isin(('RF-ResourceMatched','DMSFA-FL-QualityFirst','DMSFA-FL-Revised'))]
    costs=pd.to_numeric(constrained.feature_cost,errors='coerce')
    budgets=pd.to_numeric(constrained.feature_budget,errors='coerce')
    if (costs.isna()|budgets.isna()).any() or (costs>budgets+1e-7).any():
        raise AssertionError('Resource constraint missing or violated in resource-limited methods')
    v4=grid.set_index('method').loc['DMSFA-FL-QualityFirst']
    rf=grid.set_index('method').loc['RF-ResourceMatched']
    fixed=grid.set_index('method').loc['Random Forest Importance']
    x=details.pivot(index='client',columns='method',values='cert_local_f1')
    comp=pd.DataFrame({'client':x.index,'v4_F1':x['DMSFA-FL-QualityFirst'].values,
                       'RF_budget_F1':x['RF-ResourceMatched'].values,
                       'RF_fixed_F1':x['Random Forest Importance'].values})
    comp['v4_minus_RF_budget']=comp.v4_F1-comp.RF_budget_F1
    comp=comp.sort_values('v4_minus_RF_budget')
    output=root/'Scorecard_ResourceFair';output.mkdir(exist_ok=True)
    grid.to_csv(output/'resource_fair_summary.csv',index=False)
    details.to_csv(output/'resource_fair_client_metrics.csv',index=False)
    comp.to_csv(output/'resource_fair_client_gaps.csv',index=False)
    rel=100*(v4.cert_local_f1/rf.cert_local_f1-1) if rf.cert_local_f1>0 else float('nan')
    report_lines=[
      '# E2: Fair resource-matched RF vs DMSFA-FL v4',
      '', 'This is an **exploratory validation** comparison, not a held-out test result.',
      'The fixed-28 RF arm is shown for reference; it is **not resource constrained**.',
      'The RF-ResourceMatched arm uses pooled client-TRAIN feature ranking, each client-round DMSFA budget, and mask-aware aggregation.',
      '', '## Final-round comparison', '',grid.round(5).to_markdown(index=False),
      '',f'v4 vs resource-matched RF certification F1: **{rel:+.2f}% relative**.',
      f'v4 vs fixed-28 RF certification F1: **{100*(v4.cert_local_f1/fixed.cert_local_f1-1):+.2f}% relative**.',
      '', '## Client-level gaps (v4 - resource-matched RF)', '', comp.round(5).to_markdown(index=False),
      '', '## Caveats', '- Only exploratory validation; 1 seed cannot establish a reliable advantage.',
      '- Same simulation-based resource cap and aggregation for both resource-limited selectors; selection and computation overhead may differ.',
      '- Resource budgets are simulated, not physical hardware cost or energy readings.',
      '- The v4 quality threshold may remain unmet; resource feasibility is not quality feasibility.',
      '- The original Fed-FeRe GRU architecture is not reproduced here.',
      '- Certification data were not used for feature selection or tuning, and held-out TEST was not opened.',
    ]
    (output/'resource_fair_report.md').write_text('\n'.join(report_lines)+'\n')
    print('\n===== E2 RESOURCE-FAIR CERTIFICATION COMPARISON =====')
    print(grid.round(5).to_string(index=False))
    print(f'v4 vs resource-matched RF: {rel:+.2f}% relative client certification Macro-F1')
    print(f'v4 vs original fixed-28 RF: {100*(v4.cert_local_f1/fixed.cert_local_f1-1):+.2f}%')
    print('Resource budget check: PASS for every recorded constrained client-round at final round')
    print('\n===== CLIENT GAPS =====')
    print(comp.round(5).to_string(index=False))
    print('Report saved:',output/'resource_fair_report.md')
    print('VALIDATION ONLY; no test data opened.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',required=True)
    args=p.parse_args();report(args.results)
