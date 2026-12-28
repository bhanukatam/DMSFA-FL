#!/usr/bin/env python3
"""Read-only aggregation of separately measured E11 frozen-checkpoint inference times.

Uses only existing E11 CSV/JSON, not dataset, model weights, or held-out TEST.
No new inference, training, or network activity occurs in this script.
"""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

SEEDS = [42, 123, 456, 789, 2026]
E2_STEM = 'seed{seed}_5r_3e_balanced_DMSFA_quality_first_v4_RESOURCE_FAIR_E2_RF_budget_vs_v4_s{seed}'
EXPECTED_METHODS = ('DMSFA-FL-QualityFirst', 'DMSFA-FL-Revised', 'RF-ResourceMatched', 'Random Forest Importance')
KPI = 'client_mean_median_ms_per_sample'
T95 = {2:12.706,3:4.303,4:3.182,5:2.776}


def read_rows(root:Path,seeds):
    rows=[]; controls=None; missing=[]
    for seed in seeds:
        run_name=E2_STEM.format(seed=seed)
        d=root/'DMSFA_Experiments/Experiment_11/Results/CurrentInference_Validation'/run_name
        csv_file=d/'e11_inference_summary.csv'; meta_file=d/'e11_inference_manifest.json'
        if not csv_file.is_file() or not meta_file.is_file():
            missing.append(str(d));continue
        meta=json.loads(meta_file.read_text())
        if int(meta['seed'])!=seed:raise ValueError(f'Seed mismatch: {d}')
        if Path(meta['source_run']).name!=run_name:raise ValueError(f'Wrong checkpoint source: {d}')
        if int(meta['final_round'])!=5:raise ValueError(f'Expected five rounds: {d}')
        with csv_file.open(newline='') as f:
            entries=list(csv.DictReader(f))
        methods=[x['method'] for x in entries]
        if len(entries)!=4 or set(methods)!=set(EXPECTED_METHODS) or len(set(methods))!=4:
            raise ValueError(f'Incorrect method inventory: {d}: {methods}')
        for row in entries:
            row_seed={
                'seed':seed,'method':row['method'],'device':row['device'],
                'batch_size':int(row['batch_size']),'iterations':int(row['iterations']),
                'model_parameters':int(row['model_parameters']),
                'checkpoint_tensors_bytes':int(row['checkpoint_tensors_bytes']),
                'mean_client_features':float(row['mean_client_features']),
                'union_features':int(row['union_features']),
                'client_mean_median_ms_per_sample':float(row[KPI]),
                'client_worst_median_ms_per_sample':float(row['client_worst_median_ms_per_sample']),
                'union_median_ms_per_sample':float(row['union_median_ms_per_sample']),
            }
            if not all(math.isfinite(row_seed[k]) and row_seed[k]>0 for k in
                       ['client_mean_median_ms_per_sample','client_worst_median_ms_per_sample','union_median_ms_per_sample']):
                raise ValueError(f'Invalid measured latency in {d}: {row["method"]}')
            if row_seed['client_worst_median_ms_per_sample']+1e-9 < row_seed[KPI]:
                raise ValueError(f'Worst faster than mean: {d}: {row["method"]}')
            if row_seed['union_features']<row_seed['mean_client_features']:
                raise ValueError(f'Union smaller than mean mask: {d}')
            if row_seed['model_parameters']<1 or row_seed['checkpoint_tensors_bytes']<1:
                raise ValueError(f'Invalid checkpoint metadata: {d}')
            control=(row_seed['device'],row_seed['batch_size'],row_seed['iterations'],
                     row_seed['model_parameters'],row_seed['checkpoint_tensors_bytes'])
            if controls is None: controls=control
            elif controls!=control:raise ValueError(f'Protocol/device/model mismatch: {d}: {control} != {controls}')
            if (str(meta['device']),int(meta['batch_size']),int(meta['repeats'])) != control[:3]:
                raise ValueError(f'Manifest timing mismatch: {d}')
            rows.append(row_seed)
    return rows,missing,controls


def ci(vals):
    n=len(vals)
    if n<2: return None
    mean=statistics.mean(vals)
    sd=statistics.stdev(vals)
    t=T95.get(n,1.96)
    half=t*sd/math.sqrt(n)
    return (mean-half,mean+half)


def write_csv(path,records):
    if not records:return
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)


def aggregate(root:Path,output:Path,seeds=SEEDS,strict=True,figures=True):
    rows,missing,controls=read_rows(root,seeds)
    completed=[s for s in seeds if sum(r['seed']==s for r in rows)==4]
    if strict and missing:raise ValueError(f'Incomplete E11 measured inference {len(completed)}/{len(seeds)}, missing: {missing}')
    if not rows:raise ValueError('No completed seed data')
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/'E11_INFERENCE_PER_SEED.csv',rows)
    records=[]
    for method in EXPECTED_METHODS:
        a=[r for r in rows if r['method']==method]
        vals=[r[KPI] for r in a]
        interv=ci(vals)
        records.append(dict(method=method,seeds=len(vals),mean_client_ms_per_sample=statistics.mean(vals),
                sd_client_ms_per_sample=statistics.stdev(vals) if len(vals)>1 else 0.0,
                ci95_low_ms_per_sample=interv[0] if interv else '',
                ci95_high_ms_per_sample=interv[1] if interv else '',
                mean_union_ms_per_sample=statistics.mean(r['union_median_ms_per_sample'] for r in a),
                mean_client_features=statistics.mean(r['mean_client_features'] for r in a)))
    write_csv(output/'E11_INFERENCE_SUMMARY_5SEEDS.csv',records)
    paired=[]
    for method in EXPECTED_METHODS:
        if method=='RF-ResourceMatched':continue
        values=[]
        for seed in completed:
            m=next(r for r in rows if r['seed']==seed and r['method']==method)
            ref=next(r for r in rows if r['seed']==seed and r['method']=='RF-ResourceMatched')
            values.append(m[KPI]-ref[KPI])
        inter=ci(values)
        paired.append(dict(method=method,reference='RF-ResourceMatched',seeds=len(values),
                mean_paired_difference_ms_per_sample=statistics.mean(values),
                ci95_low=inter[0] if inter else '',ci95_high=inter[1] if inter else ''))
    write_csv(output/'E11_INFERENCE_PAIRED_DIFFERENCES.csv',paired)
    fmt=lambda v:'not estimable' if v is None else f'[{v[0]:.7f}, {v[1]:.7f}]'
    md=['# E11 — five-seed frozen-model inference timing audit (VALIDATION ONLY)','',
        f'**Matched seed groups:** {len(completed)}/{len(seeds)}. Seeds completed: {completed}.',
        f'**Missing source runs:** {len(missing)}.','',
        'Protocol: same E2 five-round/three-epoch CICIoT2023 checkpoints, same 39-input full-width MLP,',
        'batch size '+str(controls[1])+', '+str(controls[2])+' timed repetitions, device '+str(controls[0])+'.',
        'Per-client figures are the mean of each saved client-mask **median batch time divided by batch size**,',
        'not single-event latency. Historical masks are applied by dense multiplication.','',
        '| Method | Seeds | Mean ms/sample | Seed SD | 95% t-CI (exploratory) | Union ms/sample | Mean selected features |',
        '|---|---:|---:|---:|---|---:|---:|']
    for r in records:
        a=ci([x[KPI] for x in rows if x['method']==r['method']])
        md.append(f"| {r['method']} | {r['seeds']} | {r['mean_client_ms_per_sample']:.7f} | {r['sd_client_ms_per_sample']:.7f} | {fmt(a)} | {r['mean_union_ms_per_sample']:.7f} | {r['mean_client_features']:.2f} |")
    md+=['','## Paired differences from RF-ResourceMatched','',
        '| Compared method | Mean Δ ms/sample (method minus RF) | Exploratory 95% t-CI |',
        '|---|---:|---|']
    for r in paired:
        interv=ci([next(x for x in rows if x['method']==r['method'] and x['seed']==s)[KPI]-next(x for x in rows if x['method']=='RF-ResourceMatched' and x['seed']==s)[KPI] for s in completed])
        md.append(f"| {r['method']} | {r['mean_paired_difference_ms_per_sample']:+.7f} | {fmt(interv)} |")
    md+=['','## Measurement boundaries','',
         '- Read-only aggregation of recorded E11 measured-inference CSVs and manifests: **no retraining, validation inference, or TEST access by this aggregator**.',
         '- Source timing runs used original TRAIN only to reproduce the scaler and preloaded global-validation batch for inference.',
         '- All arms use full-width dense models with masked inputs; no sparse kernel, FLOP saving, device energy or embedded inference improvement is established.',
         '- MPS synchronization is included, but time excludes feature acquisition, CPU-to-device transfer, data loading, model-selection/training, networking and dispatch overhead.',
         '- Timing on one host/device across five seeded checkpoints is **not five independent devices**, and may vary with OS scheduling, temperature and load.',
         '- Confidence intervals treat the five seeded checkpoints as paired experimental units and are exploratory, not a claim of generalizable hardware superiority.',
         '- E11 **still lacks** measured wire traffic, physical energy and well-controlled peak device RAM. An offline serializer is not deployed network traffic.',
         '- Do not interpret E11 timing as proof of Eq18 optimality, a 10% Fed-FeRe gain, or an on-device resource reduction.','']
    (output/'E11_INFERENCE_FIVESEED_REPORT.md').write_text('\n'.join(md))
    if figures:
        try:
            import matplotlib;matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(9,4.4))
            ax.bar(range(len(records)),[r['mean_client_ms_per_sample'] for r in records])
            ax.set_xticks(range(len(records)),[r['method'].replace('DMSFA-FL-','DMSFA ') for r in records],rotation=18,ha='right')
            ax.set_ylabel('Amortized median batch latency (ms/sample)')
            ax.set_title('E11: Five-seed MPS inference timing (same dense MLP)')
            fig.tight_layout();fig.savefig(output/'E11_INFERENCE_TIMING_5SEEDS.png',dpi=170);plt.close(fig)
        except ImportError:
            print('matplotlib not available: skipping optional graph')
    print(f'E11 inference aggregation: matched {len(completed)}/{len(seeds)}, missing={len(missing)}, device={controls[0]}')
    print(f'REPORT: {output/"E11_INFERENCE_FIVESEED_REPORT.md"}')
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--output',type=Path)
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--allow-incomplete',action='store_true')
    args=p.parse_args()
    root=args.root.resolve()
    out=args.output or root/'DMSFA_Experiments/Experiment_11/Results/CurrentInference_Validation/Aggregate_5Seeds'
    aggregate(root,out,args.seeds,not args.allow_incomplete)
if __name__=='__main__':main()
