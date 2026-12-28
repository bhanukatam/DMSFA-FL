#!/usr/bin/env python3
"""E10 scalability validation-only: consolidate completed E8-engine non-IID runs.

Does NOT read CICIoT data, touch held-out TEST, or train. Requires completed
arms and cross-client-count seed-wise pool, initializer and protocol checks.
Optional fallback reuses pre-existing E8 10-client seed-42 pilot at 2r/2e/6c.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEEDS=[42,123,456,789,2026]
CLIENT_COUNTS=[5,10,20]
METRICS=['mean_global_validation_client_mask_f1','global_union_macro_f1',
 'mean_independent_local_certification_macro_f1','mean_client_features',
 'mean_train_js_divergence_bits','mean_train_classes','elapsed_wall_seconds',
 'all_round_resource_violations','all_round_quality_successes']
PROTOCOL_FIELDS=('rounds','epochs','candidate_trainings','candidate_batch',
 'max_additions','max_swaps','starting_features','min_features','max_features',
 'quality_min','quality_max','qf_w_cost','qf_w_deficit','soft_eps_low',
 'soft_eps_high','batch_size','learning_rate','cert_fraction','loss','alpha',
 'regime','torch_threads')


def arm_path(root,seed,n,rounds,epochs,candidates,alpha):
    return Path(root)/f'seed{seed}_{rounds}r_{epochs}e_cand{candidates}_alpha{alpha:g}_clients{n}'/'noniid'


def check_arm(path,seed,n,rounds,epochs,candidates,alpha):
    if not path.exists():return None
    if not (path/'RUN_COMPLETE.txt').is_file():
        raise ValueError(f'Incomplete E10/E8 arm exists; refuse to ignore or overwrite it: {path}')
    if not (path/'summary.json').is_file() or not (path/'manifest.json').is_file():
        raise ValueError(f'RUN_COMPLETE but summary/manifest missing: {path}')
    s=json.loads((path/'summary.json').read_text())
    m=json.loads((path/'manifest.json').read_text())
    c=m.get('config',{})
    expected={'seed':seed,'clients':n,'rounds':rounds,'epochs':epochs,
              'candidate_trainings':candidates,'alpha':alpha,'regime':'noniid'}
    for k,v in expected.items():
        if k not in c or c[k]!=v:
            raise ValueError(f'{path}: config[{k}] expected {v!r}, got {c.get(k)!r}')
    if m.get('regime')!='noniid' or not s.get('complete'):
        raise ValueError(f'{path}: untrusted or incomplete arm')
    if 'pool_signature' not in s or 'model_init_sha256' not in s:
        raise ValueError(f'{path}: missing pool/init audit')
    if m.get('data_sources')!=['splits/train.csv','splits/validation.csv'] or not m.get('no_test_access'):
        raise ValueError(f'{path}: TEST data-isolation audit incomplete')
    if s.get('active_clients')!=n:
        raise ValueError(f'{path}: not all clients active in final round ({s.get("active_clients")}/{n})')
    for k in METRICS:
        if k not in s:raise ValueError(f'{path}: missing metric {k}')
    return {'summary':s,'manifest':m,'path':str(path)}


def intervals(values):
    vals=np.asarray(values,dtype=float)
    if len(vals)<2:return None
    half=float(t.ppf(.975,len(vals)-1)*np.std(vals,ddof=1)/np.sqrt(len(vals)))
    return float(vals.mean()-half),float(vals.mean()+half)


def aggregate(root, fallback_root, output, seeds, clients, rounds=2, epochs=2, candidates=6,
              alpha=.3, allow_e8_fallback=True):
    root,fallback_root,out=Path(root),Path(fallback_root),Path(output)
    out.mkdir(parents=True,exist_ok=True)
    records=[];missing=[];seed_groups={};fallback_sources=[]
    for seed in seeds:
        arms={}
        for n in clients:
            primary=arm_path(root,seed,n,rounds,epochs,candidates,alpha)
            arm=check_arm(primary,seed,n,rounds,epochs,candidates,alpha)
            if arm is None and allow_e8_fallback and n==10:
                alternate=arm_path(fallback_root,seed,n,rounds,epochs,candidates,alpha)
                arm=check_arm(alternate,seed,n,rounds,epochs,candidates,alpha)
                if arm is not None:
                    fallback_sources.append({'seed':seed,'clients':n,'path':str(alternate)})
            if arm is None:
                missing.append({'seed':seed,'clients':n,'expected':str(primary)});continue
            arms[n]=arm
        if len(arms)!=len(clients):continue
        anchor=arms[clients[0]]
        for n in clients[1:]:
            other=arms[n]
            if anchor['summary']['pool_signature']!=other['summary']['pool_signature']:
                raise ValueError(f'Seed {seed}: pooled TRAIN/scaler/global-validation data differ for {clients[0]} vs {n} clients')
            if anchor['summary']['model_init_sha256']!=other['summary']['model_init_sha256']:
                raise ValueError(f'Seed {seed}: initial global models differ for {clients[0]} vs {n} clients')
            ca,cb=anchor['manifest']['config'],other['manifest']['config']
            for key in PROTOCOL_FIELDS:
                if ca.get(key)!=cb.get(key):
                    raise ValueError(f'Seed {seed}: non-client-count protocol mismatch at {key} ({ca.get(key)} vs {cb.get(key)})')
            if anchor['manifest'].get('source_sha256')!=other['manifest'].get('source_sha256'):
                raise ValueError(f'Seed {seed}: source code hashes differ across client counts')
        seed_groups[seed]=arms
        for n in clients:
            s=arms[n]['summary']
            records.append({'seed':seed,'clients':n,'output_path':arms[n]['path'],
                           **{k:s[k] for k in METRICS}})
    df=pd.DataFrame(records)
    df.to_csv(out/'E10_complete_seed_client_arms.csv',index=False)
    manifest={'requested_seeds':seeds,'client_counts':clients,'rounds':rounds,
        'epochs':epochs,'candidate_trainings':candidates,'alpha':alpha,
        'complete_seed_groups':list(seed_groups),'missing_arms':missing,
        'reused_e8_10client_arms':fallback_sources,'validation_only':True,
        'test_access':False,'protocol':'original v4 E12 selector via unchanged E8 nonIID FL engine'}
    (out/'E10_AGGREGATION_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    lines=['# E10 — client-count scalability with v4 federated engine (VALIDATION ONLY)','',
       f'Requested **{len(seeds)} seeds × {len(clients)} client counts**; complete matched seed groups: **{len(seed_groups)}/{len(seeds)}**.',
       f'Seeds: {seeds}; client counts: {clients}; non-IID Dirichlet alpha={alpha:g}, {rounds} rounds, {epochs} local epochs, {candidates} selector candidates.',
       f'Missing arms: `{json.dumps(missing)}`.','',
       '| Client count | Matched seeds | Fixed global-validation client-mask Macro-F1 | Mean features | Train JS divergence (bits) | Host wall time (s) | Simulated violations | Quality successes |',
       '|---:|---:|---:|---:|---:|---:|---:|---:|']
    if len(df):
        for n in clients:
            q=df[df.clients==n]
            lines.append(f'| {n} | {len(q)} | {q.mean_global_validation_client_mask_f1.mean():.5f} | '
                f'{q.mean_client_features.mean():.2f} | {q.mean_train_js_divergence_bits.mean():.5f} | '
                f'{q.elapsed_wall_seconds.mean():.2f} | {int(q.all_round_resource_violations.sum())} | '
                f'{int(q.all_round_quality_successes.sum())} |')
        lines+=['','## Paired seed-wise change in final-round Macro-F1','',
            '| Comparison | Mean difference | 95% t-CI (n ≥ 2; exploratory) |',
            '|---|---:|---|']
        wide=df.pivot(index='seed',columns='clients',values='mean_global_validation_client_mask_f1')
        base=clients[0]
        for n in clients[1:]:
            delta=(wide[n]-wide[base]).dropna()
            ci=intervals(delta)
            cint=f'[{ci[0]:+.5f}, {ci[1]:+.5f}]' if ci else 'Not estimable with one seed'
            lines.append(f'| {n} vs {base} clients | {delta.mean():+.5f} | {cint} |')
        if 10 in clients and 20 in clients:
            delta=(wide[20]-wide[10]).dropna();ci=intervals(delta)
            cint=f'[{ci[0]:+.5f}, {ci[1]:+.5f}]' if ci else 'Not estimable with one seed'
            lines.append(f'| 20 vs 10 clients | {delta.mean():+.5f} | {cint} |')
        fig,ax=plt.subplots(figsize=(7.5,4.4))
        for seed,z in df.groupby('seed'):
            z=z.sort_values('clients')
            ax.plot(z.clients,z.mean_global_validation_client_mask_f1,marker='o',alpha=.4,label=f'Seed {seed}')
        av=df.groupby('clients').mean(numeric_only=True).reset_index()
        ax.plot(av.clients,av.mean_global_validation_client_mask_f1,marker='s',lw=2.5,label='Mean of complete seeds')
        ax.set(xlabel='Number of federated clients',ylabel='Final fixed-global-validation client-mask Macro-F1',
               title='E10 scalability: controlled v4 non-IID validation')
        ax.set_xticks(clients);ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout()
        fig.savefig(out/'E10_macro_f1_vs_clients.png',dpi=160);plt.close(fig)
        fig,ax=plt.subplots(figsize=(7.5,4.2))
        ax.plot(av.clients,av.mean_client_features,marker='o',label='Mean selected features')
        ax.set(xlabel='Number of federated clients',ylabel='Mean selected features',title='E10 feature allocation vs client count')
        ax.set_xticks(clients);ax.grid(alpha=.2);fig.tight_layout()
        fig.savefig(out/'E10_features_vs_clients.png',dpi=160);plt.close(fig)
        lines+=['','## Complete-seed per-arm results','',
            '| Seed | Clients | Macro-F1 | Mean features | JS divergence |',
            '|---:|---:|---:|---:|---:|']
        for r in df.sort_values(['seed','clients']).itertuples():
            lines.append(f'| {r.seed} | {r.clients} | {r.mean_global_validation_client_mask_f1:.5f} | '
                f'{r.mean_client_features:.2f} | {r.mean_train_js_divergence_bits:.5f} |')
    lines+=['','## Scope and interpretation','',
      '- All comparisons use the **same original TRAIN and global validation set, scaler and initial global MLP within each seed**, verified using E8 manifests. Only the capacity-balanced non-IID partition client count changes.',
      '- **Non-IID label divergence can change with client count.** Consequently a detection-quality difference cannot be attributed solely to the number of clients; statistical heterogeneity and per-client sample sizes are also changing.',
      '- Fixed global-validation client-mask Macro-F1 is the principal comparable result; union-mask Macro-F1 is an optimistic reference, not evidence of deployable client-local quality.',
      '- Timing is wall-clock on the host machine, with candidate retraining and local validation; it is not device-level CPU/energy or a network-latency measurement. Client-count experiments do not simulate real network contention.',
      '- The existing E8 engine handles TRAIN and validation only; **held-out TEST is never read**. No original Eq18 guarantee, fully faithful Fed-FeRe comparison or ≥10% improvement is established.',
      '- This short protocol is an **exploratory scalability study**; do not conflate it with a separately registered 5-round 3-epoch 12-candidate benchmark.',
      f'- E8 10-client fallback reused: `{json.dumps(fallback_sources)}`.',
      '- Do not label the requested multi-seed study complete unless all seed groups are complete.','']
    (out/'E10_SCALABILITY_REPORT.md').write_text('\n'.join(lines))
    print(f'E10 matched complete groups {len(seed_groups)}/{len(seeds)}; missing arms={len(missing)}, E8 10-client references reused={len(fallback_sources)}')
    print(f'REPORT: {out/"E10_SCALABILITY_REPORT.md"}')
    if len(df):
        print(df[['seed','clients','mean_global_validation_client_mask_f1','mean_client_features','mean_train_js_divergence_bits']].sort_values(['seed','clients']).to_string(index=False))
    return manifest


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',default='DMSFA_Experiments/Experiment_10/Results/Scalability_v4')
    ap.add_argument('--fallback-root',default='DMSFA_Experiments/Experiment_08/Results/IID_nonIID_v4')
    ap.add_argument('--output',default='DMSFA_Experiments/Experiment_10/Results/Scalability_v4/Aggregate_5Seeds')
    ap.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    ap.add_argument('--client-counts',nargs='+',type=int,default=CLIENT_COUNTS)
    ap.add_argument('--rounds',type=int,default=2)
    ap.add_argument('--epochs',type=int,default=2)
    ap.add_argument('--candidate-trainings',type=int,default=6)
    ap.add_argument('--alpha',type=float,default=.3)
    ap.add_argument('--no-e8-fallback',action='store_true')
    a=ap.parse_args()
    aggregate(a.root,a.fallback_root,a.output,a.seeds,a.client_counts,a.rounds,a.epochs,
              a.candidate_trainings,a.alpha,not a.no_e8_fallback)

if __name__=='__main__':main()
