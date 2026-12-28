#!/usr/bin/env python3
"""Paired E8 IID/non-IID aggregator: complete arm pairs only, check protocol hashes."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEEDS=[42,123,456,789,2026]
METRICS=['mean_global_validation_client_mask_f1','global_union_macro_f1',
         'mean_independent_local_certification_macro_f1','mean_client_features',
         'mean_train_js_divergence_bits','mean_train_classes']


def aggregate(root, rounds, epochs, candidates,alpha,clients,seeds,output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    paired=[];missing=[]
    for seed in seeds:
        folder=Path(root)/f'seed{seed}_{rounds}r_{epochs}e_cand{candidates}_alpha{alpha:g}_clients{clients}'
        records={}
        for regime in ('iid','noniid'):
            sub=folder/regime
            if not (sub/'RUN_COMPLETE.txt').exists() or not (sub/'summary.json').exists():
                missing.append({'seed':seed,'regime':regime,'path':str(sub)})
            else:
                record=json.loads((sub/'summary.json').read_text())
                man=json.loads((sub/'manifest.json').read_text())
                records[regime]={'summary':record,'manifest':man}
        if len(records)!=2:continue
        a,b=records['iid'],records['noniid']
        if a['summary']['pool_signature']!=b['summary']['pool_signature']:
            raise ValueError(f'Seed {seed} IID/nonIID pooled source or scaler differs')
        if a['summary']['model_init_sha256']!=b['summary']['model_init_sha256']:
            raise ValueError(f'Seed {seed} IID/nonIID model initializer differs')
        if (a['manifest']['config']['rounds']!=b['manifest']['config']['rounds'] or
            a['manifest']['config']['epochs']!=b['manifest']['config']['epochs']):
            raise ValueError('Config mismatch')
        paired.append({'seed':seed,**{f'{r}_{m}':records[r]['summary'][m] for r in ('iid','noniid') for m in METRICS},
             **{f'delta_noniid_minus_iid_{m}':b['summary'][m]-a['summary'][m] for m in METRICS},
             'iid_violations':a['summary']['all_round_resource_violations'],
             'noniid_violations':b['summary']['all_round_resource_violations'],
             'iid_successes':a['summary']['all_round_quality_successes'],
             'noniid_successes':b['summary']['all_round_quality_successes']})
    df=pd.DataFrame(paired)
    df.to_csv(out/'E8_paired_seeds.csv',index=False)
    lines=['# E8 — IID vs non-IID five-seed matched-protocol validation','',
       f'- Requested seeds: {seeds}; **complete pairs: {len(paired)}/{len(seeds)}**.',
       f'- Missing arms: {json.dumps(missing)}.','',
       '| Metric | IID mean | non-IID mean | Difference (non-IID minus IID) |',
       '|---|---:|---:|---:|']
    if paired:
        for met in METRICS:
            left=float(df[f'iid_{met}'].mean());right=float(df[f'noniid_{met}'].mean())
            lines.append(f'| {met} | {left:.5f} | {right:.5f} | {right-left:+.5f} |')
        lines.extend(['',f'- Simulated budget violations: IID **{int(df.iid_violations.sum())}**, non-IID **{int(df.noniid_violations.sum())}**.',
                      f'- Absolute quality passes: IID **{int(df.iid_successes.sum())}**, non-IID **{int(df.noniid_successes.sum())}**.'])
        diffs=df['delta_noniid_minus_iid_mean_global_validation_client_mask_f1'].to_numpy()
        if len(diffs)>=2:
            sem=float(np.std(diffs,ddof=1)/np.sqrt(len(diffs)))
            quant=float(t.ppf(.975,df=len(diffs)-1))
            lines.append(f'- Paired difference in fixed-global-validation client-mask F1: **{diffs.mean():+.5f}**, 95% t-CI **[{diffs.mean()-quant*sem:+.5f}, {diffs.mean()+quant*sem:+.5f}]** (n={len(diffs)} seeds; exploratory).')
        fig,ax=plt.subplots(figsize=(7.1,4.4))
        x=np.arange(len(df));width=.35
        ax.bar(x-width/2,df['iid_mean_global_validation_client_mask_f1'],width,label='IID')
        ax.bar(x+width/2,df['noniid_mean_global_validation_client_mask_f1'],width,label='non-IID')
        ax.set_xticks(x,df['seed'].astype(str));ax.set_ylim(0,1)
        ax.set(xlabel='Seed',ylabel='Final round mean global-val client-mask Macro-F1',title='E8 — paired partition regimes')
        ax.legend();fig.tight_layout();fig.savefig(out/'E8_paired_global_validation.png',dpi=160);plt.close(fig)
    lines.extend(['',
      '**Interpretation:** Both regimes use the same raw TRAIN, train/local-validation pool split, scaler, global validation and model initializer within each seed. Their local selection and certification populations differ by design. Prefer fixed global-validation client-mask F1 for cross-regime quality comparison; the global union is an optimistic deployment reference.',
      'Partitioning here is capacity-balanced Dirichlet label-skew, not naturally observed IoT deployment heterogeneity.',
      'No held-out TEST access. Not an original Eq18 proof or a faithful Fed-FeRe comparison.',
      '**Do not call the E8 five-seed study complete unless all requested paired arms are complete.**',''])
    (out/'E8_FIVESEED_REPORT.md').write_text('\n'.join(lines))
    print(f'E8 complete pairs {len(paired)}/{len(seeds)} missing arms={len(missing)}; report {out/"E8_FIVESEED_REPORT.md"}')
    if paired:
        print(df[['seed','iid_mean_global_validation_client_mask_f1','noniid_mean_global_validation_client_mask_f1','delta_noniid_minus_iid_mean_global_validation_client_mask_f1']].to_string(index=False))
    return len(paired)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',default='DMSFA_Experiments/Experiment_08/Results/IID_nonIID_v4')
    ap.add_argument('--rounds',type=int,default=5);ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--candidate-trainings',type=int,default=12)
    ap.add_argument('--alpha',type=float,default=.3);ap.add_argument('--clients',type=int,default=10)
    ap.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    ap.add_argument('--output',default='DMSFA_Experiments/Experiment_08/Results/IID_nonIID_v4/Aggregate_5Seeds')
    args=ap.parse_args()
    aggregate(args.root,args.rounds,args.epochs,args.candidate_trainings,args.alpha,args.clients,args.seeds,args.output)
if __name__=='__main__':main()
