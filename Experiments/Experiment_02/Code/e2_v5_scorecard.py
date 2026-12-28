#!/usr/bin/env python3
"""Read-only independent-certification E2 v5 vs v4, local and pooled RF."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

METHODS=['RF-ResourceMatched','RF-LocalResourceMatched',
         'DMSFA-FL-QualityFirst','DMSFA-FL-v5-ResourceSwap']
REFERENCE='Random Forest Importance'


def report(path):
    root=Path(path)
    if not (root/'RUN_COMPLETE.txt').exists():raise ValueError('Run not marked complete')
    manifest=json.loads((root/'manifest.json').read_text())
    cfg=manifest['config']
    if manifest['test_data_accessed'] is not False or not cfg['v5_e2']:
        raise ValueError('This report only accepts completed v5 exploratory validation')
    df=pd.read_csv(root/'client_round_metrics.csv')
    summary=pd.read_csv(root/'final_validation_summary.csv')
    final=df[df['round']==int(cfg['rounds'])]
    methods=[REFERENCE]+METHODS
    rows=[]; details=[]
    for method in methods:
        x=final[final.method==method].sort_values('client')
        if len(x)!=int(manifest['client_count']):
            raise ValueError(f'Missing certified client rows for {method}')
        scores=pd.to_numeric(x['certification_local_macro_f1'],errors='coerce')
        if scores.isna().any() or not scores.between(0,1).all():
            raise ValueError(f'Invalid certification F1 in {method}')
        s=summary[summary.method==method]
        if len(s)!=1:raise ValueError(f'Missing or duplicate summary: {method}')
        s=s.iloc[0]
        rows.append({'method':method,'cert_local_macro_f1':float(scores.mean()),
          'worst_client_macro_f1':float(scores.min()),'global_union_macro_f1':float(s.global_union_macro_f1),
          'mean_client_features':float(s.mean_client_features),'union_features':int(s.union_features),
          'absolute_quality_successes':s.get('quality_success_count',np.nan),
          'mean_candidate_trainings':s.get('mean_candidate_trainings',np.nan),
          'feature_selection_wall_seconds':s.get('feature_selection_wall_seconds',np.nan)})
        for _,r in x.iterrows():
            if method in METHODS:
                cost=float(r.feature_cost);budget=float(r.feature_budget)
                if not np.isfinite(cost) or not np.isfinite(budget) or cost>budget+1e-7:
                    raise AssertionError(f'Hard resource limit failure: {method} client {r.client}')
            details.append({'client':int(r.client),'method':method,
                'cert_local_macro_f1':float(r.certification_local_macro_f1),
                'selected_features':int(r.selected_features),
                'cost':r.get('feature_cost'), 'budget':r.get('feature_budget')})
    table=pd.DataFrame(rows); clients=pd.DataFrame(details)
    piv=clients.pivot(index='client',columns='method',values='cert_local_macro_f1')
    gaps=pd.DataFrame({'client':piv.index,
      'v5':piv['DMSFA-FL-v5-ResourceSwap'].to_numpy(),
      'v4':piv['DMSFA-FL-QualityFirst'].to_numpy(),
      'RF_local_budget':piv['RF-LocalResourceMatched'].to_numpy(),
      'RF_pooled_budget':piv['RF-ResourceMatched'].to_numpy()})
    gaps['v5_minus_v4']=gaps.v5-gaps.v4
    gaps['v5_minus_local_RF']=gaps.v5-gaps.RF_local_budget
    gaps['v5_minus_pooled_RF']=gaps.v5-gaps.RF_pooled_budget
    view=table.set_index('method')
    v5=view.loc['DMSFA-FL-v5-ResourceSwap']
    def delta(other):
        b=view.loc[other]['cert_local_macro_f1']
        return float(100*(v5.cert_local_macro_f1/b-1)) if b>0 else float('nan')
    delta_v4=delta('DMSFA-FL-QualityFirst');delta_loc=delta('RF-LocalResourceMatched')
    delta_pool=delta('RF-ResourceMatched')
    all_guards=bool(v5.worst_client_macro_f1>=view.loc['RF-LocalResourceMatched'].worst_client_macro_f1
         and v5.worst_client_macro_f1>=view.loc['RF-ResourceMatched'].worst_client_macro_f1)
    out=root/'Scorecard_v5';out.mkdir(parents=True,exist_ok=True)
    table.to_csv(out/'v5_method_summary.csv',index=False)
    clients.to_csv(out/'v5_client_certification.csv',index=False)
    gaps.to_csv(out/'v5_client_gaps.csv',index=False)
    lines=['# E2 v5: independent client certification (exploratory validation)',
      '',f'Run: `{root}`',f'Seed: {cfg["seed"]}; rounds: {cfg["rounds"]}; local epochs: {cfg["epochs"]}.',
      '',table.round(5).to_markdown(index=False),'',
      f'- v5 vs v4: **{delta_v4:+.2f}% relative** certification Macro-F1.',
      f'- v5 vs local-training RF under same simulated budgets: **{delta_loc:+.2f}%**.',
      f'- v5 vs pooled-training RF under same simulated budgets: **{delta_pool:+.2f}%**.',
      f'- v5 worst-client guards vs both constrained RF baselines: **{all_guards}**.',
      '- The fixed-28 RF arm is unconstrained and must NOT be called resource-matched.',
      '- V4 and v5 both use identical candidate retraining limits and hard budgets; v5 incurs additional local RF ranking preprocessing.',
      '- Comparison is single-seed exploratory validation, not independent held-out TEST.',
      '- Selection and certification are separated; repeated variant development on these splits can still overfit model selection.',
      '- Simulated resource constraints are not measured device energy, memory or latency.',
      f'- V5 absolute Eq.(18) quality successes at final round: {v5.absolute_quality_successes if pd.notna(v5.absolute_quality_successes) else "unavailable"} out of {manifest["client_count"]}.',
      '', '## Client-level gaps','',gaps.round(5).to_markdown(index=False),'']
    (out/'v5_validation_report.md').write_text('\n'.join(lines))
    print('\n===== E2 V5 INDEPENDENT CERTIFICATION SCORECARD =====')
    print(table.round(5).to_string(index=False))
    print(f'v5 vs v4: {delta_v4:+.2f}% | vs local RF budget: {delta_loc:+.2f}% | vs pooled RF budget: {delta_pool:+.2f}%')
    print('Worst-client guards passed:',all_guards)
    print('Saved:',out/'v5_validation_report.md')
    print('VALIDATION ONLY; NO HELD-OUT TEST DATA OPENED')
    return table,gaps

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',required=True)
    args=p.parse_args();report(args.results)
