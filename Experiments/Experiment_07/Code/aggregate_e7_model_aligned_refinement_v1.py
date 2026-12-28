#!/usr/bin/env python3
"""Aggregate exact five saved E7 mask-refinement seeds (no training/dataset read)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT=Path(__file__).resolve().parents[3]
SEEDS=(42,123,456,789,2026)

def aggregate(root):
    rows=[]
    for seed in SEEDS:
        folder=Path(root)/f'seed{seed}_5r_3e_cand12_clients10'
        if not (folder/'RUN_COMPLETE.txt').exists():raise FileNotFoundError('missing or incomplete five-seed result: '+str(folder))
        d=json.loads((folder/'summary.json').read_text())
        if d['seed']!=seed or not d.get('complete') or not d.get('no_test_access'):
            raise ValueError('invalid result provenance: '+str(folder))
        clients=pd.read_csv(folder/'per_client_refinement.csv')
        if len(clients)!=10 or clients.client.nunique()!=10 or not (clients.new_features==clients.original_features).all():
            raise ValueError('incomplete client or changed feature count: '+str(folder))
        if (clients.new_cost>clients.budget+1e-7).any() or (clients.new_cost>clients.original_cost+1e-7).any():
            raise ValueError('resource cap broken: '+str(folder))
        rows.append(d)
    df=pd.DataFrame(rows)
    a=df.refined_dmsfa_global_val_macro_f1.to_numpy(float)
    b=df.saved_full_fedavg_global_val_macro_f1.to_numpy(float)
    diff=a-b
    mean_diff=diff.mean();ci_half=2.7764451051977987*diff.std(ddof=1)/np.sqrt(len(diff))
    base=df.original_dmsfa_global_val_macro_f1.mean()
    refined=a.mean();control=b.mean()
    source={'seeds':list(SEEDS),'mean_dmsfa_before':float(base),'mean_dmsfa_after':float(refined),
        'mean_full_fedavg':float(control),'relative_change_in_dmsfa_pct':float(100*(refined/base-1)),
        'relative_vs_fedavg_pct':float(100*(refined/control-1)),
        'five_percent_threshold':float(1.05*control),'five_percent_achieved':bool(refined>=1.05*control),
        'seed_count_passing_five_percent':int(np.sum(a>=1.05*b)),
        'mean_paired_diff':float(mean_diff),'paired_95pct_t_ci':[float(mean_diff-ci_half),float(mean_diff+ci_half)],
        'mean_feature_count':float(df.mean_refined_features.mean()),
        'scope':'exploratory five saved seeds / reused global validation, NOT final independent TEST'}
    out=Path(root)/'Aggregate_5Seeds';out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/'E7_MASK_REFINEMENT_FIVESEED.csv',index=False)
    (out/'summary.json').write_text(json.dumps(source,indent=2))
    (out/'E7_MASK_REFINEMENT_FIVESEED_REPORT.md').write_text(f'''# E7 — five-seed global-aligned mask refinement (exploratory validation)

All results reuse frozen trained E7 global models. Client-local selection chooses post-aggregation masks; no additional federated training or held-out TEST. This is an **experimental new formulation component**.

| Method | Global validation Macro-F1 (5 seeds) |
|---|---:|
| Original DMSFA-FL E7 | {base:.5f} |
| New DMSFA mask-refinement E7 | **{refined:.5f}** |
| Original full-feature FedAvg E7 | {control:.5f} |
| Required for +5% vs FedAvg | **{1.05*control:.5f}** |

- DMSFA within-method change: {source['relative_change_in_dmsfa_pct']:+.2f}%.
- New DMSFA vs FedAvg: {source['relative_vs_fedavg_pct']:+.2f}%.
- Paired difference (new DMSFA minus FedAvg): {mean_diff:+.5f}; exploratory 95% t-CI [{mean_diff-ci_half:+.5f}, {mean_diff+ci_half:+.5f}].
- Seeds individually passing +5%: {source['seed_count_passing_five_percent']}/5; mean threshold passed: **{source['five_percent_achieved']}**.
- Mean features/client: {source['mean_feature_count']:.2f} of 39 (same count as historical masks).

**Limitations:** Prior E7 models and global validation reused; final independent generalization remains unknown. Feature selection incurs added computation. No Eq18 minimum-cost guarantee, true Fed-FeRe reproduction, embedded energy or wire traffic measurement. A new diagnostic cannot replace original E1–E12 results or prove +5% in all experiments.
''')
    print('FIVE-SEED: DMSFA before',round(base,5),'after',round(refined,5),'FedAvg',round(control,5),'5% target',round(1.05*control,5),'met',source['five_percent_achieved'])
    print('REPORT:',out/'E7_MASK_REFINEMENT_FIVESEED_REPORT.md')
    return source

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default=str(PROJECT/'DMSFA_Experiments/Experiment_07/Results/GlobalAlignedMaskRefinement_v1'))
    aggregate(p.parse_args().root)
