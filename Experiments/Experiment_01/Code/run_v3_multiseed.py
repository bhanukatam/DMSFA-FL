#!/usr/bin/env python3
"""E1 v3 publication-prep paired multi-seed validation runner and report.

Run from the DMSFA-FL project root. No final test.csv is ever loaded.
Uses the existing v3 main implementation; does not modify its formulation.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, stdev

HOME = Path('DMSFA_Experiments')
CODE = HOME/'Shared_Code'/'DMSFA_FL_Main_v3'/'run_dmsfa_fl.py'
OUT = HOME/'Experiment_01'/'Results'/'Main_v3'
REPORT = HOME/'Experiment_01'/'Reports'/'v3_multiseed'
FIGURE = HOME/'Experiment_01'/'Graphs'/'v3_multiseed'
METHODS = ('DMSFA-FL-Original','DMSFA-FL-Revised')
METRICS = (
 'global_union_macro_f1','global_report_mean_client_mask_macro_f1',
 'mean_client_features','union_features','quality_success_count',
 'relative_success_count','mean_absolute_certification_deficit',
)
# 95% two-sided Student t values, degrees of freedom n-1, for small n.
T95 = {1:12.706,2:4.303,3:3.182,4:2.776,5:2.571,
       6:2.447,7:2.365,8:2.306,9:2.262,10:2.228,
       11:2.201,12:2.179,13:2.160,14:2.145,15:2.131,
       16:2.120,17:2.110,18:2.101,19:2.093,20:2.086}


def runspec(seed,args):
    # Seed 42 is an already completed run with precisely these CLI settings.
    tag = 'E1_v3_five_rounds' if seed==42 and is_reference_settings(args) else f'E1_v3_multiseed_fixed_seed{seed}'
    folder = f'seed{seed}_{args.rounds}r_{args.epochs}e_{args.loss}_allE1_soft_v3_pairedFormulations_{tag}'
    return tag, OUT/folder


def is_reference_settings(args):
    return (args.rounds==5 and args.epochs==3 and args.loss=='balanced' and
            args.candidate_trainings==12 and args.candidate_batch==3 and
            args.starting_features==23 and args.rf_trees==40 and
            args.rf_max_depth==16 and args.rf_min_leaf==2)


def cli_args_for_seed(seed,args,tag):
    return [sys.executable, str(CODE), '--all-e1','--compare-formulations',
        '--seed',str(seed),'--rounds',str(args.rounds),'--epochs',str(args.epochs),
        '--loss',args.loss,'--candidate-trainings',str(args.candidate_trainings),
        '--candidate-batch',str(args.candidate_batch),
        '--starting-features',str(args.starting_features),
        '--rf-trees',str(args.rf_trees),
        '--rf-max-depth',str(args.rf_max_depth),
        '--rf-min-leaf',str(args.rf_min_leaf),'--run-tag',tag]


def manifest_check(manifest,seed,args,baseline=None):
    if not isinstance(manifest,dict): raise ValueError('Invalid manifest object')
    cfg=manifest.get('config',{})
    expected={'seed':seed,'rounds':args.rounds,'epochs':args.epochs,
        'loss':args.loss,'max_candidate_trainings':args.candidate_trainings,
        'candidate_batch':args.candidate_batch,
        'starting_features':args.starting_features,'rf_trees':args.rf_trees,
        'rf_max_depth':args.rf_max_depth,'rf_min_leaf':args.rf_min_leaf,
        'compare_formulations':True,'experiment':'E1'}
    for key,value in expected.items():
        if cfg.get(key)!=value:raise ValueError(f'Manifest config mismatch {key}: {cfg.get(key)!r} != {value!r}')
    if manifest.get('client_count')!=10:raise ValueError('Expected 10 clients, not smoke-test subset')
    if manifest.get('test_data_accessed') is not False:raise ValueError('No-test-data condition not documented')
    sha=manifest.get('source_sha256',{})
    if not sha or not all(v for v in sha.values()):raise ValueError('Missing source hashes')
    if baseline is not None:
        if sha!=baseline.get('source_sha256'):raise ValueError('Code hashes differ from seed 42 / other seeds')
        if manifest.get('feature_names')!=baseline.get('feature_names'):raise ValueError('Feature definitions differ')
        if manifest.get('label_names')!=baseline.get('label_names'):raise ValueError('Label definitions differ')
        if manifest.get('dataset_splits')!=baseline.get('dataset_splits'):raise ValueError('Dataset protocol differs')
        cfg_base=dict(baseline.get('config',{})); cfg_this=dict(cfg)
        cfg_base.pop('seed',None); cfg_this.pop('seed',None)
        if cfg_this!=cfg_base:raise ValueError('Config differs across seeds (other than seed)')
    return True


def read_run(folder,seed,args,baseline=None):
    if not (folder/'RUN_COMPLETE.txt').is_file() or (folder/'RUN_INCOMPLETE.txt').exists():
        raise ValueError(f'Run incomplete: {folder}')
    mpath=folder/'manifest.json'; fpath=folder/'final_validation_summary.csv'
    if not mpath.is_file() or not fpath.is_file():raise ValueError(f'Missing manifest or summary: {folder}')
    manifest=json.loads(mpath.read_text())
    manifest_check(manifest,seed,args,baseline)
    with fpath.open(newline='') as f: records=list(csv.DictReader(f))
    unique={r['method']:r for r in records}
    if len(unique)!=len(records):raise ValueError(f'Duplicate methods: {folder}')
    if not all(m in unique for m in METHODS):raise ValueError(f'Missing paired methods in: {folder}')
    values={}
    for meth in METHODS:
        r=unique[meth]; vals={}
        for col in METRICS:
            if col not in r:raise ValueError(f'Missing metric {col}: {folder}')
            try: vals[col]=float(r[col]) if r[col] not in ('','NaN','nan','None') else float('nan')
            except ValueError as exc:raise ValueError(f'Bad {col} for {meth}: {r[col]!r}') from exc
        for name in ['global_union_macro_f1','global_report_mean_client_mask_macro_f1','mean_client_features','union_features','quality_success_count','mean_absolute_certification_deficit']:
            if not math.isfinite(vals[name]):raise ValueError(f'Nonfinite required metric: {name} in {folder}')
        if not (0<=vals['quality_success_count']<=10):raise ValueError('Invalid quality count')
        values[meth]=vals
    return manifest,values


def mean_std_ci(vals):
    n=len(vals); avg=mean(vals)
    if n<2:return avg, float('nan'),float('nan'),float('nan')
    sd=stdev(vals)
    try:
        from scipy.stats import t
        critical=float(t.ppf(.975,n-1))
    except ImportError:
        if n-1 not in T95:raise RuntimeError('Install scipy for t CI with more than 21 seeds')
        critical=T95[n-1]
    span=critical*sd/math.sqrt(n)
    return avg,sd,avg-span,avg+span


def fmt(v):return f'{v:.5f}' if math.isfinite(v) else 'n/a'


def summarize(found,args):
    # Note: do not silently aggregate incompatible runs.
    baseline=None;clean=[];bad=[]
    for seed,path in found:
        try:
            manifest,vals=read_run(path,seed,args,baseline)
            if baseline is None:baseline=manifest
            clean.append((seed,path,vals))
        except Exception as exc:
            bad.append((seed,path,str(exc)))
    if bad:
        print('\nREFUSING TO AGGREGATE: incompatible/incomplete runs:')
        for seed,path,err in bad:print(f'  seed={seed} {path}: {err}')
        raise SystemExit(2)
    if not clean:raise SystemExit('No completed compatible runs to report')
    REPORT.mkdir(parents=True,exist_ok=True)
    FIGURE.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed,path,values in clean:
        row={'seed':seed,'result_directory':str(path)}
        for key in METRICS:
            for method in METHODS:
                tag='original' if method.endswith('Original') else 'revised'
                row[f'{tag}_{key}']=values[method][key]
            a=values[METHODS[0]][key]; b=values[METHODS[1]][key]
            row[f'delta_revised_minus_original_{key}']=b-a
        rows.append(row)
    columns=list(rows[0]);output=REPORT/'paired_seed_results.csv'
    with output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)
    primary=['global_union_macro_f1','global_report_mean_client_mask_macro_f1','mean_client_features',
             'union_features','mean_absolute_certification_deficit','quality_success_count']
    stats=[]
    for key in primary:
        v0=[r[f'original_{key}'] for r in rows];v1=[r[f'revised_{key}'] for r in rows]
        deltas=[a-b for a,b in zip(v1,v0)]
        o=mean_std_ci(v0);r=mean_std_ci(v1);d=mean_std_ci(deltas)
        stats.append({'metric':key,'n':len(rows),
                      'original_mean':o[0],'original_sd':o[1],
                      'revised_mean':r[0],'revised_sd':r[1],
                      'paired_delta_mean':d[0],'paired_delta_sd':d[1],
                      'paired_delta_ci95_low':d[2],'paired_delta_ci95_high':d[3],
                      'revised_wins':sum(x>0 for x in deltas),
                      'original_wins':sum(x<0 for x in deltas),
                      'ties':sum(x==0 for x in deltas)})
    out_stats=REPORT/'paired_statistics.csv'
    with out_stats.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)
    lines=['# E1 v3: Matched-seed formulation comparison (VALIDATION ONLY)','',
        f'- Seeds: {", ".join(str(s) for s,_,_ in clean)}; n={len(clean)}.',
        f'- Training: {args.rounds} federated rounds, {args.epochs} local epochs, {args.loss} loss; 10 virtual clients.',
        f'- Selector budget: {args.candidate_trainings} subset trainings, batch {args.candidate_batch}, initial K={args.starting_features}.',
        '- **All results are from validation, not final held-out test.**',
        '- All seeds were required to have matching source hashes, settings, feature names and label definitions.',
        '- Relative-retention success is NOT absolute Eq. (18) success. Unmet absolute requirements must be reported.',
        '- The combined accuracy/cost optimization was revised from original Eq. (18); it must not be described as the original formula.',
        '- These experiments do NOT reproduce original Fed-FeRe or prove ≥10% improvement over it.',
        '- Process or virtual resource costs are not measured physical IoT energy.',
        '', '## Paired results', '',
        '| Metric | Original (mean) | Revised (mean) | Revised – original (mean) | 95% CI on paired delta |',
        '|---|---:|---:|---:|---:|']
    for s in stats:
        lines.append(f'| {s["metric"]} | {fmt(s["original_mean"])} | {fmt(s["revised_mean"])} | {fmt(s["paired_delta_mean"])} | [{fmt(s["paired_delta_ci95_low"])}, {fmt(s["paired_delta_ci95_high"])}] |')
    globalstat=next(s for s in stats if s['metric']=='global_union_macro_f1')
    ci_excludes_0=math.isfinite(globalstat['paired_delta_ci95_low']) and (globalstat['paired_delta_ci95_low']>0 or globalstat['paired_delta_ci95_high']<0)
    lines+=['',f'- Positive global-F1 paired difference in {globalstat["revised_wins"]}/{len(rows)} seeds.',
        f'- Global-F1 paired 95% t interval excludes 0: **{ci_excludes_0}** (exploratory; no multiple-comparison adjustment).',
        '- For n<3, do not interpret uncertainty estimates as reliable.',
        '- Dataset, model, hyperparameters and all metrics should be preregistered/frozen before final test evaluation.',
        '', '## Per-seed Macro-F1', '',
        '| Seed | Original global F1 | Revised global F1 | Original client-mask F1 | Revised client-mask F1 | Revised quality successes |',
        '|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {r["seed"]} | {fmt(r["original_global_union_macro_f1"])} | {fmt(r["revised_global_union_macro_f1"])} | {fmt(r["original_global_report_mean_client_mask_macro_f1"])} | {fmt(r["revised_global_report_mean_client_mask_macro_f1"])} | {r["revised_quality_success_count"]:.0f}/10 |')
    lines+=['','## Study limitations','',
        'This is an exploratory matched-seed comparison, not an IEEE-ready main claim. Feature-selection decisions may continue to use local selection validation; certification and global validation are separate as implemented in v3. '
        'Further work requires a faithful Fed-FeRe reproduction, resource calibration on hardware, multiple datasets, and final held-out evaluation.', '']
    md=REPORT/'E1_v3_multiseed_report.md';md.write_text('\n'.join(lines))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(7,4.5))
        for row in rows:
            seed=row['seed'];p=row['original_global_union_macro_f1'];q=row['revised_global_union_macro_f1']
            ax.plot(['Original','Revised'],[p,q],marker='o',label=f'Seed {seed}')
        ax.set_ylabel('Global validation Macro-F1')
        ax.set_title('E1 v3: Paired formulation comparison')
        ax.legend(loc='best',fontsize=8)
        fig.tight_layout();fig.savefig(FIGURE/'v3_paired_global_f1.png',dpi=170);plt.close(fig)
    except ImportError:
        print('matplotlib not installed: skipping optional chart.')
    print('\n===== E1 v3 MULTI-SEED COMPARISON =====')
    print(f'Completed and verified seeds: {[s for s,_,_ in clean]}')
    for s in stats:
        print(f'{s["metric"]}: original={s["original_mean"]:.5f} revised={s["revised_mean"]:.5f} paired_delta={s["paired_delta_mean"]:+.5f} 95%CI=[{fmt(s["paired_delta_ci95_low"])},{fmt(s["paired_delta_ci95_high"])}]')
    print(f'GLOBAL F1: revised wins {globalstat["revised_wins"]} of {len(rows)} seeds')
    print(f'CSV: {output}\nReport: {md}\nPlots: {FIGURE}')
    print('NO HELD-OUT TEST DATA OPENED BY THIS WRAPPER.')
    return clean


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',default='42,123,456,789,2026',help='Comma-separated integer seeds')
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--loss',choices=['balanced','standard'],default='balanced')
    p.add_argument('--candidate-trainings',type=int,default=12)
    p.add_argument('--candidate-batch',type=int,default=3)
    p.add_argument('--starting-features',type=int,default=23)
    p.add_argument('--rf-trees',type=int,default=40)
    p.add_argument('--rf-max-depth',type=int,default=16)
    p.add_argument('--rf-min-leaf',type=int,default=2)
    p.add_argument('--aggregate-only',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args(argv)
    seeds=[int(x.strip()) for x in args.seeds.split(',') if x.strip()]
    if not seeds or len(seeds)!=len(set(seeds)) or min(seeds)<0:p.error('Specify distinct nonnegative seeds')
    if not CODE.is_file():raise SystemExit(f'Missing v3 runner: {CODE}. Extract v3 ZIP first and run from project root.')
    if not Path('data/processed').exists():
        print('Warning: data/processed not visible from current working directory (aggregation alone can still work).')
    print('E1 v3 PAIRED MULTI-SEED VALIDATION — no TEST CSV access')
    print('Seeds:',seeds,'; rounds:',args.rounds,'; epochs:',args.epochs,'; 10 clients')
    found=[]
    for seed in seeds:
        tag,folder=runspec(seed,args)
        if folder.is_dir():
            # Never overwrite or silently trust incomplete/corrupt runs.
            if not args.dry_run:
                try:read_run(folder,seed,args)
                except Exception as exc:
                    raise SystemExit(f'Existing directory is NOT a valid finished run: {folder}\nReason: {exc}\nFix manually; nothing was overwritten.')
            print(f'  Seed {seed}: REUSE complete existing {folder}')
        elif args.dry_run or args.aggregate_only:
            print(f'  Seed {seed}: MISSING {folder}')
            if args.aggregate_only:continue
        else:
            OUT.mkdir(parents=True,exist_ok=True)
            cmd=cli_args_for_seed(seed,args,tag)
            REPORT.mkdir(parents=True,exist_ok=True)
            log=REPORT/f'run_seed{seed}.log'
            print(f'\n=== TRAINING SEED {seed} ===\nLogging full output to {log}',flush=True)
            with log.open('w') as f:
                proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                assert proc.stdout
                for line in proc.stdout:
                    f.write(line);f.flush()
                    if ('round ' in line and ('round 1/' in line or f'round {args.rounds}/' in line) or
                         '===== ' in line or 'Results saved:' in line or 'Traceback' in line or 'Error' in line):
                        print(line.rstrip(),flush=True)
                status=proc.wait()
            if status!=0:raise SystemExit(f'Seed {seed} failed (exit {status}). Read {log}. Other runs preserved.')
            read_run(folder,seed,args)
            print(f'  SEED {seed} COMPLETE',flush=True)
        if folder.exists():found.append((seed,folder))
    if args.dry_run:
        print('DRY RUN — no training, no result files written.');return
    summarize(found,args)

if __name__=='__main__':main()
