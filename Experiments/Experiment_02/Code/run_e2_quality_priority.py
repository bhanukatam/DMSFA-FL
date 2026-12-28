#!/usr/bin/env python3
"""E2 Phase 1: quality-priority revised DMSFA-FL vs 24-feature baselines.

Reuses the user's installed v3 main runner unchanged. No final TEST access.
Tests an exploratory, predeclared change to *only* revised soft cost weight.
DOES NOT claim 10% improvement or Eq.(18) feasibility without data.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, shutil, subprocess, sys
from pathlib import Path
from tempfile import TemporaryDirectory

BASE=Path('DMSFA_Experiments/Experiment_02')
RUNNER=Path('DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v3/run_dmsfa_fl.py')
RESULTS=BASE/'Results'/'E2_Quality_Priority'
GRAPHS=BASE/'Graphs'/'E2_Quality_Priority'
REPORTS=BASE/'Reports'/'E2_Quality_Priority'
BASELINES=('FFS','BFE','GA','Mutual Information','Random Forest Importance')
ORIGINAL='DMSFA-FL-Original'
REVISED='DMSFA-FL-Revised'
FULL='Full-Feature'
PRESET='quality24_cost002'

def dirname(seed,rounds,epochs,loss):
    return f'seed{seed}_{rounds}r_{epochs}e_{loss}_allE2_soft_v3_pairedFormulations_{PRESET}_s{seed}'

def arguments(seed,rounds,epochs,device='auto'):
    return [sys.executable,str(RUNNER),'--all-e2','--compare-formulations',
       '--seed',str(seed),'--rounds',str(rounds),'--epochs',str(epochs),'--loss','balanced',
       '--candidate-trainings','12','--candidate-batch','3','--starting-features','23',
       '--baseline-features','24','--wrapper-evals','90',
       '--wrapper-epochs','1','--wrapper-width','3',
       '--rf-trees','40','--rf-max-depth','16','--rf-min-leaf','2',
       '--soft-w-cost','0.002','--soft-w-abs','1.0','--soft-w-rel','1.0',
       '--output-root',str(RESULTS),'--run-tag',f'{PRESET}_s{seed}',
       '--device',device]

def rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))

def num(x, default=None):
    if x in ('','NaN','nan','None',None): return default
    try:return float(x)
    except (ValueError,TypeError):return default

def make_scorecard(results,seed,rounds,epochs,report_root=REPORTS,graphs_root=GRAPHS):
    results=Path(results)
    if not (results/'RUN_COMPLETE.txt').is_file():
        raise RuntimeError('Run is not complete. No scorecard generated.')
    summary=rows(results/'final_validation_summary.csv')
    clients=rows(results/'client_round_metrics.csv')
    meta=json.loads((results/'manifest.json').read_text())
    cfg=meta['config']
    if not (cfg['experiment']=='E2' and cfg['baseline_features']==24 and
            cfg['formulation']=='revised' and cfg['compare_formulations'] and
            abs(cfg['soft_w_cost']-.002)<1e-10 and cfg['seed']==seed and
            cfg['rounds']==rounds and cfg['epochs']==epochs):
        raise RuntimeError('Manifest mismatch: refusing to compare incompatible runs.')
    if meta.get('test_data_accessed') is not False:
        raise RuntimeError('Test data status unverified.')
    summary={r['method']:r for r in summary}
    required={FULL,ORIGINAL,REVISED,*BASELINES}
    if set(summary)!=required:
        raise RuntimeError(f'Missing/unexpected arms: {required-set(summary)}, {set(summary)-required}')
    metrics=[]
    for name in [FULL,*BASELINES,ORIGINAL,REVISED]:
        s=summary[name]
        cr=[r for r in clients if r['method']==name and int(r['round'])==rounds]
        if len(cr)!=10:
            raise RuntimeError(f'Expected 10 client certification rows for {name}, found {len(cr)}')
        cert_f1=[num(r['certification_local_macro_f1']) for r in cr]
        cert_acc=[num(r['certification_local_accuracy']) for r in cr]
        if any(v is None for v in cert_f1+cert_acc):raise RuntimeError('Missing local certification data')
        out=dict(method=name,global_union_macro_f1=num(s['global_union_macro_f1']),
              global_report_mean_mask_f1=num(s['global_report_mean_client_mask_macro_f1']),
              local_certification_mean_macro_f1=sum(cert_f1)/len(cert_f1),
              local_certification_mean_accuracy=sum(cert_acc)/len(cert_acc),
              mean_client_features=num(s['mean_client_features']),
              global_union_features=num(s['union_features']),
              quality_success_count=num(s['quality_success_count']),
              relative_retention_success_count=num(s['relative_success_count']))
        if any(out[k] is None for k in ('global_union_macro_f1','global_report_mean_mask_f1','mean_client_features')):
            raise RuntimeError('Missing required summary metrics')
        metrics.append(out)
    mm={r['method']:r for r in metrics}
    strongest=max((mm[m] for m in BASELINES),key=lambda x:x['local_certification_mean_macro_f1'])
    subject=mm[REVISED]
    difference=subject['local_certification_mean_macro_f1']-strongest['local_certification_mean_macro_f1']
    relative_gain=(100*difference/strongest['local_certification_mean_macro_f1']
                   if strongest['local_certification_mean_macro_f1']>0 else None)
    feature_gap=subject['mean_client_features']-24
    feature_near=abs(feature_gap)<=2.0
    full_features=mm[FULL]['mean_client_features']
    savings=100*(full_features-subject['mean_client_features'])/full_features
    quality_guard=subject['local_certification_mean_macro_f1']>=mm[FULL]['local_certification_mean_macro_f1']-.01
    meets_10=bool(relative_gain is not None and relative_gain>=10 and feature_near and quality_guard and
        subject['quality_success_count']==10)
    report_root=Path(report_root);graphs_root=Path(graphs_root)
    report_root.mkdir(parents=True,exist_ok=True)
    graphs_root.mkdir(parents=True,exist_ok=True)
    outfile=report_root/f'{results.name}_scorecard.csv'
    with outfile.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
    hist=report_root/f'{results.name}_summary.md'
    lines=['# E2 quality-priority matched-budget exploratory comparison','',
       f'- Seed: {seed}; rounds: {rounds}; local epochs: {epochs}; balanced CE; 10 clients',
       '- Backbone: common 64-32 MLP; training-only preprocessing and feature ranking',
       '- Fixed-feature baselines: **24 features**; FFS/BFE/GA each limited to **90 wrapper trainings**',
       '- Revised selector change vs the existing v3 protocol: `soft_w_cost=0.002` instead of 0.01',
       '- Revised DMSFA risk/quality constraints **unchanged**; bounded candidate retrainings=12',
       '- Local certification mean is across client-own disjoint certification partitions, NOT pooled global Macro-F1.',
       '- Global union-mask and global-report mask averages are separate outcomes, not substitutes for local certification.',
       '- This experiment uses simulated resource capacities, not measured device energy.',
       '- No final held-out test data accessed. This is NOT a faithful original Fed-FeRe GRU reproduction.','',
       '## Results','',
       '| Method | Global union F1 | Mean global-report client-mask F1 | Mean local certification F1 | Mean client features | Union features |',
       '|---|---:|---:|---:|---:|---:|']
    for m in metrics:
        lines.append('| '+m['method']+' | '+ ' | '.join(f"{m[k]:.5f}" if k not in ('mean_client_features','global_union_features') else f"{m[k]:.1f}" for k in
          ('global_union_macro_f1','global_report_mean_mask_f1','local_certification_mean_macro_f1','mean_client_features','global_union_features'))+' |')
    lines += ['', '## Prespecified 10% objective and guardrails','',
       f'- Strongest fixed-feature baseline **by client-local certification F1**: **{strongest["method"]}**, score {strongest["local_certification_mean_macro_f1"]:.5f}.',
       f'- Revised v3 client-local certification F1: **{subject["local_certification_mean_macro_f1"]:.5f}**.',
       f'- Relative difference: **{relative_gain:+.2f}%**.' if relative_gain is not None else '- Relative difference: undefined (zero baseline).',
       f'- DMSFA mean features: {subject["mean_client_features"]:.2f} (fixed 24; difference {feature_gap:+.2f}); near-budget within ±2 features: **{feature_near}**.',
       f'- Features reduced versus all {full_features:.0f}: **{savings:.2f}%**.',
       f'- Predeclared client-certification quality guardrail (no worse than full-feature by 0.01 absolute): **{quality_guard}**.',
       f'- Independent absolute quality successes: **{subject["quality_success_count"]:.0f}/10**.',
       f'- All guardrails + ≥10% certification-F1 criterion met: **{meets_10}**.',
       '', '## Interpretation and limitations','',
       '- This is single-seed development/validation evidence; no statistical significance claim.',
       '- If the feature counts diverge, a ±2 budget tolerance is insufficient for a strict feature-budget match. Report the mismatch.',
       '- Absolute quality failure must remain explicit; relative-retention success does not prove Equation (18).',
       '- If a 10% gain is not obtained, record it as NOT ACHIEVED and retain the model/data outputs without manipulating scores.',
       '- Compare final selected model variants only after a separate repeated-seed validation and frozen held-out TEST protocol.',
       '',f'- Source results: `{results}`','',f'- Run manifest SHA256: `{hashlib.sha256((results/"manifest.json").read_bytes()).hexdigest()}`','']
    hist.write_text('\n'.join(lines))
    for p in results.glob('e2_*.png'):
        dest=graphs_root/(results.name+'_'+p.name)
        if not dest.exists():shutil.copy2(p,dest)
    print('\n===== E2 PHASE-1 FAIRNESS SCORECARD =====',flush=True)
    for m in metrics:
        print(f"{m['method']:<26} global={m['global_union_macro_f1']:.5f} cert-local={m['local_certification_mean_macro_f1']:.5f} client_features={m['mean_client_features']:.1f}")
    print(f'Strongest fixed-K local-certification baseline: {strongest["method"]}')
    print(f'Revised vs strongest baseline: {relative_gain:+.2f}% (local certification F1)' if relative_gain is not None else 'Baseline F1 zero: relative difference undefined')
    print(f'Near 24-feature budget: {feature_near}; client quality guard: {quality_guard}; Eq18 absolute success: {subject["quality_success_count"]:.0f}/10')
    print(f'10% target with all guardrails: {"MET" if meets_10 else "NOT ACHIEVED"}')
    print(f'Report: {hist}\nCSV: {outfile}\nGraphs: {graphs_root}',flush=True)
    return dict(relative_gain=relative_gain,near_budget=feature_near,quality_guard=quality_guard,meets_10=meets_10)

def self_test():
    assert dirname(42,5,3,'balanced')=='seed42_5r_3e_balanced_allE2_soft_v3_pairedFormulations_quality24_cost002_s42'
    args=arguments(42,5,3)
    assert args[args.index('--baseline-features')+1]=='24'
    assert args[args.index('--soft-w-cost')+1]=='0.002'
    assert args[args.index('--wrapper-evals')+1]=='90'
    with TemporaryDirectory() as td:
        td=Path(td);td.mkdir(exist_ok=True)
        (td/'RUN_COMPLETE.txt').write_text('ok')
        (td/'manifest.json').write_text(json.dumps({'test_data_accessed':False,'config':{
            'experiment':'E2','baseline_features':24,'formulation':'revised',
            'compare_formulations':True,'soft_w_cost':.002,'seed':42,'rounds':5,'epochs':3}}))
        names=[FULL,*BASELINES,ORIGINAL,REVISED]
        with (td/'final_validation_summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['method','global_union_macro_f1','global_report_mean_client_mask_macro_f1',
                'mean_client_features','union_features','quality_success_count','relative_success_count'])
            w.writeheader()
            for m in names:
                w.writerow(dict(method=m,global_union_macro_f1=.5,global_report_mean_client_mask_macro_f1=.49,
                    mean_client_features=39 if m==FULL else 23.7 if m==REVISED else 24,
                    union_features=39 if m==FULL else 29,quality_success_count=0 if m==REVISED else '',relative_success_count=''))
        with (td/'client_round_metrics.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['method','round','client','certification_local_macro_f1','certification_local_accuracy'])
            w.writeheader()
            for m in names:
                for cid in range(10):
                    w.writerow(dict(method=m,round=5,client=cid,certification_local_macro_f1=.48 if m==FULL else .47 if m==REVISED else .43,
                          certification_local_accuracy=.55))
        r=make_scorecard(td,42,5,3,td/'reports',td/'graphs')
        assert r['relative_gain']>0 and r['near_budget'] and not r['meets_10']
        assert list((td/'reports').glob('*_summary.md'))
    print('\nPASS: CLI preset, budget/manifest validation, certified-client metric and scorecard; synthetic data ONLY.')
    print('NO PROJECT DATA OR HELD-OUT TEST DATA ACCESSED.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test',action='store_true')
    mode.add_argument('--dry-run',action='store_true')
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--report',action='store_true')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--device',choices=['auto','cpu','mps'],default='auto')
    a=p.parse_args()
    if a.self_test:return self_test()
    if a.seed<0 or a.rounds<1 or a.epochs<1:p.error('Bad seed, rounds or epochs')
    path=RESULTS/dirname(a.seed,a.rounds,a.epochs,'balanced')
    command=arguments(a.seed,a.rounds,a.epochs,a.device)
    if a.dry_run:
        print('RUNNER:',RUNNER,'exists:',RUNNER.is_file())
        print('RESULTS:',path)
        print('COMMAND:',' '.join(command))
        print('No training or files written.')
        return
    if a.run:
        if not RUNNER.is_file():raise SystemExit(f'Missing main v3 runner: {RUNNER}')
        if path.exists():raise SystemExit(f'Refusing overwrite: {path}; use --report if complete.')
        result=subprocess.run(command,check=False)
        if result.returncode:raise SystemExit(f'Main v3 failed (exit {result.returncode}). Check {path}/RUN_INCOMPLETE.txt and logs.')
    make_scorecard(path,a.seed,a.rounds,a.epochs)

if __name__=='__main__':main()
