#!/usr/bin/env python3
"""Print ACTUALLY RECORDED paired-formulation results. No fabricated scores."""
import argparse
from pathlib import Path
import pandas as pd


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--experiment',type=int,choices=[1,2],default=1)
    p.add_argument('--run-dir',type=Path,default=None)
    args=p.parse_args()
    root=(Path('DMSFA_Experiments')/f'Experiment_{args.experiment:02d}'/'Results'/'Main_v3')
    if args.run_dir:
        run=args.run_dir
    else:
        candidates=sorted(root.glob('*/RUN_COMPLETE.txt'),key=lambda f:f.stat().st_mtime,reverse=True)
        if not candidates:raise SystemExit(f'No completed v3 run found under {root}')
        run=candidates[0].parent
    required=('final_validation_summary.csv','client_round_metrics.csv','validation_round_metrics.csv','manifest.json','RUN_COMPLETE.txt')
    for n in required:
        if not (run/n).exists():raise SystemExit(f'Missing {n} in {run}: no complete result')
    d=pd.read_csv(run/'final_validation_summary.csv')
    print('\nRESULTS FROM:',run)
    fields=['method','global_union_macro_f1','global_report_mean_client_mask_macro_f1',
            'mean_client_features','union_features','quality_success_count',
            'relative_success_count','mean_absolute_certification_deficit']
    print(d[fields].round(5).to_string(index=False))
    s=d.set_index('method')
    a='DMSFA-FL-Original';b='DMSFA-FL-Revised'
    if a in s.index and b in s.index:
        for key in ('global_union_macro_f1','global_report_mean_client_mask_macro_f1'):
            old=float(s.loc[a,key]);new=float(s.loc[b,key])
            print(f'\nPAIRED {key}: original={old:.5f}, revised={new:.5f}, '
                  f'absolute_difference={new-old:+.5f}, '
                  f'relative_difference={(100*(new-old)/old):+.2f}%' if old else
                  f'\n{key}: original=0; relative difference undefined')
        rd=(pd.read_csv(run/'client_round_metrics.csv'))
        rd=rd[rd.method.isin([a,b])]
        if 'resource_feasible' in rd:
            for method,gr in rd.groupby('method'):
                print(f'\n{method}: certified ABS quality success={gr.quality_target_met.fillna(False).sum()}/'
                      f'{len(gr)} client-rounds, resource feasibility reported separately')
    else:
        print('\nOriginal/revised paired comparison is not present in this run.')
    print('\nThis is validation evidence only, NOT independent TEST performance or a Fed-FeRe reproduction.')

if __name__=='__main__':main()
