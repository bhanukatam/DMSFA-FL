#!/usr/bin/env python3
"""Read-only E2 v5 paired five-seed report (seed is statistical unit)."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

SEEDS=[42,123,456,789,2026]
METHODS=['DMSFA-FL-v5-ResourceSwap','DMSFA-FL-QualityFirst',
         'RF-ResourceMatched','RF-LocalResourceMatched','Random Forest Importance']

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='DMSFA_Experiments/Experiment_02/Results/ResourceSwap_v5')
    p.add_argument('--output',default='DMSFA_Experiments/Experiment_02/Reports/ResourceSwap_v5/paired_five_seed')
    a=p.parse_args();root=Path(a.root);out=Path(a.output)
    results=[]
    for seed in SEEDS:
        tag=f'E2_v5_full_s{seed}'
        run=root/f'seed{seed}_5r_3e_balanced_DMSFA_quality_first_v4_V5_RESOURCE_SWAP_{tag}'
        if not (run/'RUN_COMPLETE.txt').exists():
            raise SystemExit(f'Missing completed seed {seed}: {run}')
        m=json.loads((run/'manifest.json').read_text())
        cfg=m['config']
        if cfg['seed']!=seed or cfg['rounds']!=5 or cfg['epochs']!=3 or not cfg['v5_e2'] or m['test_data_accessed'] is not False:
            raise SystemExit(f'Incompatible protocol or incomplete provenance in seed {seed}')
        summary=pd.read_csv(run/'final_validation_summary.csv')
        client=pd.read_csv(run/'client_round_metrics.csv')
        client=client[client['round']==5]
        for method in METHODS:
            x=client[client.method==method]
            if len(x)!=int(m['client_count']) or int(m['client_count'])!=10:
                raise SystemExit(f'Seed {seed} missing client certification: {method}')
            s=summary[summary.method==method]
            if len(s)!=1:raise SystemExit(f'Missing summary {method} seed {seed}')
            f=pd.to_numeric(x.certification_local_macro_f1,errors='coerce')
            if f.isna().any():raise SystemExit(f'NaN certification F1 {method} seed {seed}')
            results.append({'seed':seed,'method':method,'cert_local_macro_f1':float(f.mean()),
               'worst_client_macro_f1':float(f.min()),
               'global_union_macro_f1':float(s.iloc[0].global_union_macro_f1),
               'avg_client_features':float(s.iloc[0].mean_client_features),
               'union_features':int(s.iloc[0].union_features)})
    df=pd.DataFrame(results)
    # Paired deltas per seed, never treat 50 clients as independent samples.
    def pair(other,col='cert_local_macro_f1'):
        grid=df.pivot(index='seed',columns='method',values=col)
        a=grid['DMSFA-FL-v5-ResourceSwap'].to_numpy();b=grid[other].to_numpy()
        d=a-b;n=len(d);mean=float(np.mean(d));sd=float(np.std(d,ddof=1))
        margin=float(student_t.ppf(.975,n-1)*sd/np.sqrt(n))
        return {'baseline':other,'metric':col,'v5_mean':float(a.mean()),
          'baseline_mean':float(b.mean()),'paired_mean_delta':mean,
          'relative_gain_percent':100*mean/float(b.mean()) if b.mean()>0 else float('nan'),
          'CI95_lower':mean-margin,'CI95_upper':mean+margin,
          'seeds_v5_won':int(np.sum(d>0)),'n_seeds':n}
    paired=pd.DataFrame([pair(base) for base in METHODS if base!='DMSFA-FL-v5-ResourceSwap']+
       [pair('RF-ResourceMatched','worst_client_macro_f1'),
        pair('RF-LocalResourceMatched','worst_client_macro_f1')])
    out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/'v5_five_seed_results.csv',index=False)
    paired.to_csv(out/'v5_paired_inference.csv',index=False)
    lines=['# E2 v5 paired five-seed validation',
        '', 'Five independent **seed-level** pairs. 95% Student-t intervals use n=5; exploratory, not proof of superiority.',
        'Per-client observations within each seed are NOT treated as independent replicates.',
        '', '## Per-seed metrics','',df.round(5).to_markdown(index=False),
        '', '## Paired comparisons','',paired.round(5).to_markdown(index=False),
        '', '## Mandatory caveats','',
        '- V5 is a novel bounded search heuristic, not original Eq18 or an optimal solution.',
        '- Local RF rankings add selection overhead. Compare selection time as well as deployment masks.',
        '- Certification remains an internal split repeatedly used during method development; reserve held-out TEST for a locked final method.',
        '- All methods must be evaluated under the same resource, risk, and training conditions; pooled RF has different data visibility.',
        '- Measure simulated quality feasibility and actual platform resources separately; no 10% gain is assumed.', '']
    (out/'v5_five_seed_report.md').write_text('\n'.join(lines))
    print('\n===== E2 V5 FIVE-SEED PAIRED SUMMARY =====')
    print(paired.round(5).to_string(index=False))
    print('Saved:',out/'v5_five_seed_report.md')

if __name__=='__main__':main()
