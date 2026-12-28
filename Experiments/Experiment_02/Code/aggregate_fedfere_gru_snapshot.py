#!/usr/bin/env python3
"""Read only complete GRU summary.json files. Exploratory architecture comparison."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

PROJECT=Path(__file__).resolve().parents[3]
MODES=('global_budget_cap','native_threshold','full_features')

def run(args):
    inp=Path(args.input_root);report=Path(args.report_root)
    report.mkdir(parents=True,exist_ok=True)
    records=[];lines=[
        '# Fed-FeRe-inspired one-step GRU — validation-only audit',
        '',
        '**NOT an original Fed-FeRe reproduction and NOT an equal-backbone DMSFA comparison.**',
        '',
        'GRU has 2 layers of 256 units by default, sequence length **1**. No real temporal data.',
        'The original article reported different CIC-TON-IoT inputs/classes; this is CICIoT2023 (39 features, 34 classes).',
        'All scores are local *pre-aggregation* independent client certification Macro-F1; TEST untouched.',
        'q=0.30 was calibrated after observing earlier validation results; CIs are exploratory.',
        '', '| Mode | Complete seed pairs | GRU F1 | DMSFA v4 MLP F1 | Relative DMSFA advantage | Mean GRU features | GRU budget violations | Paired 95% CI (DMSFA - GRU) |',
        '|---|---:|---:|---:|---:|---:|---:|---|'
    ]
    all_complete=True
    for mode in args.modes:
        pairs=[];missing=[];plain=[]
        for seed in args.seeds:
            folder=inp/f'seed{seed}_{args.rounds}r_{args.epochs}e_{args.loss}'/mode
            summary=folder/'summary.json'
            if not (folder/'RUN_COMPLETE.txt').is_file() or not summary.is_file():
                missing.append(seed);continue
            s=json.loads(summary.read_text())
            if s['status']!='complete_validation_only' or s.get('sequence_length')!=1:
                missing.append(seed);continue
            v4=s.get('reference_v4_cert_macro_f1')
            plain.append((seed,s))
            if v4 is not None:pairs.append((seed,float(v4),float(s['mean_independent_local_certification_macro_f1']),s))
        if missing or len(pairs)<len(args.seeds):all_complete=False
        n=len(pairs)
        if n:
            v4=np.array([x[1] for x in pairs]);control=np.array([x[2] for x in pairs]);diff=v4-control
            ci=stats.t.interval(.95,n-1,loc=float(diff.mean()),scale=float(stats.sem(diff))) if n>=2 and diff.std(ddof=1)>0 else (None,None)
            rel=100*(v4.mean()/control.mean()-1) if control.mean()>0 else float('nan')
            control_f1=float(control.mean());v4_f1=float(v4.mean())
            feature=float(np.mean([x[3]['mean_client_features'] for x in pairs]))
            viol=int(sum(x[3]['all_round_resource_violations'] for x in pairs))
            ci_txt=(f'[{ci[0]:+.5f}, {ci[1]:+.5f}]' if ci[0] is not None else 'n/a')
            records.append({'mode':mode,'paired_seeds':n,'mean_v4_f1':v4_f1,'mean_gru_f1':control_f1,
                            'relative_v4_gain_pct':rel,'mean_gru_features':feature,
                            'gru_budget_violations':viol,'paired_ci_low':ci[0],'paired_ci_high':ci[1],
                            'paired_p_value_exploratory':float(stats.ttest_rel(v4,control).pvalue) if n>=2 and diff.std(ddof=1)>0 else None})
            lines.append(f'| {mode} | {n}/{len(args.seeds)} | {control_f1:.5f} | {v4_f1:.5f} | {rel:+.2f}% | {feature:.2f} | {viol} | {ci_txt} |')
        else:
            lines.append(f'| {mode} | 0/{len(args.seeds)} | — | — | — | — | — | — |')
        lines.append('')
        lines.append(f'**{mode}:** Missing seeds: {missing if missing else "none"}; complete runs: {len(plain)}; matched reference pairs: {n}.')
    lines += ['', '## Interpretation limits','',
              '- Comparing GRU with DMSFA MLP changes **model architecture and feature-selection strategy simultaneously**.',
              '- Snapshot GRU uses one time step; no temporal dependencies are available or learned.',
              '- A shared feature mask with zeroed inputs still transports a dense, fixed-shape GRU parameter state.',
              '- Common-mask resource caps are simulated; full-feature GRU may violate them.',
              '- The paper’s original binary dataset and temporal input representation were not reconstructed.',
              '- The first calibrated q was selected using validation; no held-out TEST has been accessed.',
              '- Do NOT claim original-paper improvement, 10% superiority, or Eq18 sufficiency from this output.',
              '',f'## Status: {"COMPLETE" if all_complete else "INCOMPLETE"} for all modes and requested seeds.',
              '']
    dest=report/'ONE_STEP_GRU_VALIDATION_REPORT.md'
    dest.write_text('\n'.join(lines))
    csvpath=report/'one_step_gru_paired_summary.csv'
    with csvpath.open('w',newline='') as f:
        fields=['mode','paired_seeds','mean_v4_f1','mean_gru_f1','relative_v4_gain_pct','mean_gru_features','gru_budget_violations','paired_ci_low','paired_ci_high','paired_p_value_exploratory']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
    print('ONE-STEP GRU VALIDATION AUDIT: '+('COMPLETE' if all_complete else 'INCOMPLETE'))
    for row in records:
        print(f" {row['mode']}: pairs={row['paired_seeds']}, GRU F1={row['mean_gru_f1']:.5f}, DMSFA v4 MLP F1={row['mean_v4_f1']:.5f}, GRU features={row['mean_gru_features']:.2f}")
    print(f'REPORT: {dest}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,123,456,789,2026])
    p.add_argument('--modes',choices=MODES,nargs='+',default=['global_budget_cap'])
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--loss',default='balanced')
    p.add_argument('--input-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_02/Results/FedFeRe_OneStepGRU'))
    p.add_argument('--report-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_02/Reports/FedFeRe_OneStepGRU'))
    run(p.parse_args())

if __name__=='__main__':main()
