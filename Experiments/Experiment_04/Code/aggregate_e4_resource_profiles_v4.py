#!/usr/bin/env python3
"""Aggregate *only complete* E4 controlled-v4 resource-profile runs.

No training or held-out TEST access. Missing seeds explicitly reported.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3]
PROFILES=['R1_highly_constrained','R2_moderately_constrained','R3_reference','R4_resource_rich']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',default=str(ROOT/'DMSFA_Experiments/Experiment_04/Results/ResourceProfiles_v4'))
    p.add_argument('--seeds',nargs='+',type=int,default=[42,123,456,789,2026])
    p.add_argument('--state-source',default='v4_final')
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--candidate-trainings',type=int,default=12)
    args=p.parse_args()
    base=Path(args.output_root);out=base/'Aggregate_5Seeds';out.mkdir(parents=True,exist_ok=True)
    frames=[];missing=[];rows=[]
    for seed in args.seeds:
        folder=base/f'seed{seed}_{args.state_source}_{args.epochs}e_cand{args.candidate_trainings}'
        if not (folder/'RUN_COMPLETE.txt').exists() or not (folder/'summary.json').exists():
            missing.append(seed);continue
        summary=json.loads((folder/'summary.json').read_text())
        if not summary.get('complete') or summary.get('seed')!=seed:
            missing.append(seed);continue
        df=pd.read_csv(folder/'client_profile_metrics.csv')
        if len(df)!=summary['clients']*len(PROFILES) or set(df.profile)!=set(PROFILES):
            raise ValueError(f'Malformed E4 output {folder}')
        if len(df[df.duplicated(['client','profile'])]):raise ValueError(f'Duplicate client-profile {folder}')
        frames.append(df)
        for profile in PROFILES:
            g=df[df.profile==profile]
            rows.append({'seed':seed,'profile':profile,'f1':float(g.certification_macro_f1.mean()),
              'features':float(g.selected_features.mean()),'cost':float(g.selected_cost.mean()),
              'budget':float(g.budget.mean()),'quality_successes':int(g.quality_met.sum()),
              'resource_violations':int(g.resource_violation.sum())})
    lines=['# E4 — Four simulated resource profiles, v4 selector (validation only)','',
        f'Complete seeds: **{len(args.seeds)-len(missing)}/{len(args.seeds)}**; missing: **{missing}**.','',
        '| Profile | Seeds | Client cases | Mean budget | Mean features | Mean client-cert Macro-F1 | Quality successes | Simulated budget violations |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    if frames:
        all_df=pd.concat(frames,ignore_index=True)
        all_df.to_csv(out/'E4_ALL_CLIENT_PROFILES.csv',index=False)
        summary=pd.DataFrame(rows)
        summary.to_csv(out/'E4_PER_SEED_PROFILE.csv',index=False)
        by=all_df.groupby('profile',as_index=False).agg(
          client_cases=('client','size'),mean_budget=('budget','mean'),
          mean_features=('selected_features','mean'),mean_cost=('selected_cost','mean'),
          mean_f1=('certification_macro_f1','mean'),quality_successes=('quality_met','sum'),
          resource_violations=('resource_violation','sum'),
          mean_selector_sec=('selector_wall_seconds','mean'),
          mean_cpu_sec=('host_cpu_seconds','mean'))
        by['order']=by.profile.map({k:i for i,k in enumerate(PROFILES)})
        by=by.sort_values('order').drop(columns='order')
        by.to_csv(out/'E4_FIVESEED_SUMMARY.csv',index=False)
        for _,x in by.iterrows():
            lines.append(f'| {x.profile} | {len(args.seeds)-len(missing)} | {int(x.client_cases)} | {x.mean_budget:.2f} | '
              f'{x.mean_features:.2f} | {x.mean_f1:.5f} | {int(x.quality_successes)} | {int(x.resource_violations)} |')
        transitions=0;changed=0;decreases=0
        for seed,grp in all_df.groupby('seed'):
            for client,cgrp in grp.groupby('client'):
                ordered=cgrp.set_index('profile').loc[PROFILES].reset_index()
                counts=ordered.selected_features.to_numpy()
                decreases+=int(np.sum(np.diff(counts)<0))
        for seed in args.seeds:
            f=base/f'seed{seed}_{args.state_source}_{args.epochs}e_cand{args.candidate_trainings}'/'mask_transitions.csv'
            if f.is_file():
                t=pd.read_csv(f);transitions+=len(t);changed+=int(t.mask_changed.sum())
        lines.extend(['',f'Adjacent-profile selected masks changed: **{changed}/{transitions}**.',
          f'Observed feature-count decreases when resources increased: **{decreases}** client transitions.',
          'These are controlled **simulated resource fractions**, not measured IoT CPU, device RAM, battery or bandwidth. The simulated cost proxy is not measured energy. The model is a frozen post-FL checkpoint with local candidate retraining, **not an E4 multi-round federated experiment**.',''])
        fig,ax=plt.subplots(figsize=(7,4.2))
        ax.plot(by.profile,by.mean_features,'o-',label='Selected features')
        ax.plot(by.profile,by.mean_budget,'s--',label='Simulated budget')
        ax.tick_params(axis='x',rotation=15);ax.grid(alpha=.2);ax.legend();ax.set(ylabel='Feature count / budget proxy',title='E4 — pooled five-seed resource response')
        fig.tight_layout();fig.savefig(out/'E4_AGG_RESOURCE_RESPONSE.png',dpi=170);plt.close(fig)
        print(by.to_string(index=False),flush=True)
    else:
        lines.append('| No completed experiments yet | 0 | 0 | – | – | – | – | – |')
    lines.extend(['','All metric selection uses TRAIN/SELECTION; independent CERTIFICATION is reporting only. No held-out TEST access.','No paper Eq18 minimum-sufficiency or physical resource saving is established.',''])
    (out/'E4_FIVESEED_REPORT.md').write_text('\n'.join(lines))
    print(f'E4 complete seeds {len(args.seeds)-len(missing)}/{len(args.seeds)}; missing={missing}',flush=True)
    print(f'REPORT: {out/"E4_FIVESEED_REPORT.md"}',flush=True)

if __name__=='__main__':main()
