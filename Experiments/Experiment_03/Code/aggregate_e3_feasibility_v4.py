#!/usr/bin/env python3
"""Read-only aggregate of completed current-v4 E3 bounded feasibility studies."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output-root',default='DMSFA_Experiments/Experiment_03/Results/FeasibilityGrid_v4')
    p.add_argument('--seeds',nargs='+',type=int,default=[42,123,456,789,2026])
    p.add_argument('--state-source',choices=['fresh','v4_final'],default='v4_final')
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--candidate-trainings',type=int,default=12)
    a=p.parse_args();root=Path(a.output_root)
    summary_rows=[];client_rows=[];all_candidates=[];missing=[]
    for seed in a.seeds:
        folder=root/f'seed{seed}_{a.state_source}_{a.epochs}e_cand{a.candidate_trainings}'
        if not(folder/'RUN_COMPLETE.txt').exists():missing.append(seed);continue
        record=json.loads((folder/'summary.json').read_text());summary_rows.append(record)
        client_rows.append(pd.read_csv(folder/'client_feasibility.csv'))
        all_candidates.append(pd.read_csv(folder/'all_candidate_metrics.csv'))
    if not summary_rows:raise SystemExit('No complete E3 runs found; run the pilot first.')
    clients=pd.concat(client_rows,ignore_index=True)
    candidates=pd.concat(all_candidates,ignore_index=True)
    grid=candidates.groupby(['condition','requested_k'],dropna=False).agg(
      cases=('client','count'),mean_f1=('certification_macro_f1','mean'),
      mean_bal_acc=('certification_balanced_accuracy','mean'),
      selection_quality_successes=('selection_quality_met','sum'),
      certification_quality_successes=('certification_quality_met','sum'),
      resource_feasible_cases=('resource_feasible','sum'),
      mean_cost=('feature_cost','mean'),mean_train_time_s=('training_seconds','mean')).reset_index()
    out=root/'Aggregate_5Seeds';out.mkdir(parents=True,exist_ok=True)
    grid.to_csv(out/'grid_performance_5seeds.csv',index=False)
    clients.to_csv(out/'client_feasibility_5seeds.csv',index=False)
    pd.DataFrame(summary_rows).to_csv(out/'per_seed_summary.csv',index=False)
    n=len(clients)
    grid_success=int(clients.observed_feasible_grid_success.sum())
    grid_cert_success=int(clients.smallest_tested_feasible_k_cert_success.fillna(False).astype(bool).sum())
    main=['# E3 — current-v4 bounded minimum-sufficiency evidence','',
        f'Complete seeds **{len(summary_rows)}/{len(a.seeds)}**; missing: **{missing}**.',
        f'Client-cases: **{n}**; reference: **{a.state_source}**; no held-out TEST use.','',
        '| Metric | Outcome |','|---|---:|',
        f'| Mean full-39 independent client Macro-F1 | {clients.full_f1.mean():.5f} |',
        f'| Full-39 certification target met | {int(clients.full_quality_met.sum())}/{n} |',
        f'| Full-39 simulated resource feasible | {int(clients.full_resource_feasible.sum())}/{n} |',
        f'| Budgeted grid: SELECTION threshold met | {grid_success}/{n} |',
        f'| Budgeted grid: chosen subset also independently certified | {grid_cert_success}/{n} |',
        f'| v4 mean independent client Macro-F1 | {clients.v4_f1.mean():.5f} |',
        f'| v4 certification target met | {int(clients.v4_quality_met.sum())}/{n} |',
        f'| v4 average selected features | {clients.v4_k.mean():.2f} |','',
        '## Per-budget observations','',
        '| Candidate condition | K | Cases | Mean certified F1 | Mean balanced accuracy | Passed selection target | Passed independent certification | Resource feasible |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for _,x in grid.iterrows():
        label=str(x['condition']);k=int(x['requested_k'])
        main.append(f'| {label} | {k} | {int(x["cases"])} | {x["mean_f1"]:.5f} | {x["mean_bal_acc"]:.5f} | {int(x["selection_quality_successes"])} | {int(x["certification_quality_successes"])} | {int(x["resource_feasible_cases"])} |')
    main += ['', '## Scope and nonclaims','',
     '- Grid minimum is **minimum of the tested K values** on local SELECTION data, never a global combinatorial optimum.',
     '- No sufficient subset found does not prove that no sufficient subset exists. Search budget, architecture and training time may limit attainable quality.',
     '- CERTIFICATION must not be used to select K; it is a separate evaluation.',
     '- Full-39 is a quality reference and may exceed the resource budget.',
     '- Source state is an existing v4 checkpoint; E3 retraining is local and does not run federated rounds.',
     '- Simulated feature-cost budget is not measured CPU, RAM, communication or energy.',
     '- Five-seed validation results are exploratory: final held-out TEST must remain untouched until a frozen protocol.','']
    report=out/'E3_FIVESEED_FEASIBILITY_REPORT.md'
    report.write_text('\n'.join(main))
    print(f'Complete E3 seeds {len(summary_rows)}/{len(a.seeds)} missing={missing}; client cases {n}',flush=True)
    print(f'full_39 mean F1={clients.full_f1.mean():.5f}, quality passes={int(clients.full_quality_met.sum())}/{n}',flush=True)
    print(f'budgeted fixed-grid selection sufficient={grid_success}/{n}, independently certified={grid_cert_success}/{n}',flush=True)
    print(f'v4 mean F1={clients.v4_f1.mean():.5f}, quality passes={int(clients.v4_quality_met.sum())}/{n}',flush=True)
    print(f'REPORT: {report}',flush=True)
if __name__=='__main__':main()
