#!/usr/bin/env python3
"""Read-only paired validation reports for Fed-FeRe-style MLP control(s) vs E12 v4.

No TEST access, no training. Missing seeds are explicitly incomplete.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

MODES=('native_threshold','global_budget_cap','chi2_count_matched')
PROJECT=Path(__file__).resolve().parents[3]


def summarize_difference(diffs):
    diffs=np.asarray(diffs,dtype=float)
    n=len(diffs)
    if not n:return {'n':0,'mean':None,'ci_low':None,'ci_high':None,'p_value':None}
    mean=float(diffs.mean())
    if n<2:return {'n':1,'mean':mean,'ci_low':None,'ci_high':None,'p_value':None}
    sd=float(diffs.std(ddof=1))
    if sd==0.0:
        # A deterministic zero difference across seeds is not a t-test result.
        return {'n':n,'mean':mean,'ci_low':mean,'ci_high':mean,
                'p_value':(1.0 if mean==0 else None)}
    half=float(t.ppf(.975,n-1)*sd/np.sqrt(n))
    tval=mean/(sd/np.sqrt(n))
    pval=float(2*t.sf(abs(tval),n-1))
    return {'n':n,'mean':mean,'ci_low':mean-half,'ci_high':mean+half,'p_value':pval}


def report(args):
    source=Path(args.output_root)
    dest=Path(args.report_root)
    dest.mkdir(parents=True,exist_ok=True)
    rows=[];missing=[]
    for seed in args.seeds:
        ref=Path(args.reference_root)/f'seed{seed}_{args.rounds}r_{args.epochs}e_{args.loss}_cand{args.reference_candidates}'/'full'
        if not (ref/'RUN_COMPLETE.txt').is_file():
            missing.append(f'{seed}:E12 full reference');continue
        refsum=json.loads((ref/'summary.json').read_text())
        for mode in MODES:
            p=source/f'seed{seed}_{args.rounds}r_{args.epochs}e_{args.loss}'/mode
            if not (p/'RUN_COMPLETE.txt').is_file():
                missing.append(f'{seed}:{mode}');continue
            s=json.loads((p/'summary.json').read_text())
            a=float(refsum['mean_independent_local_certification_macro_f1'])
            b=float(s['mean_independent_local_certification_macro_f1'])
            rows.append({'seed':seed,'mode':mode,'dmsfa_cert_f1':a,'comparison_cert_f1':b,
                 'paired_delta_full_minus_control':a-b,
                 'relative_improvement_pct':100*(a/b-1) if b>0 else None,
                 'dmsfa_worst_client_f1':float(refsum['worst_client_certification_macro_f1']),
                 'control_worst_client_f1':float(s['worst_client_certification_macro_f1']),
                 'dmsfa_mean_features':float(refsum['mean_client_features']),
                 'control_mean_features':float(s['mean_client_features']),
                 'control_resource_violations_total':int(s['all_round_resource_violations']),
                 'dmsfa_resource_violations_total':int(refsum.get('all_round_resource_violations',0))})
    by_seed=pd.DataFrame(rows)
    if not by_seed.empty:by_seed.to_csv(dest/'paired_by_seed.csv',index=False)
    out=[]
    for mode in MODES:
        sub=by_seed.loc[by_seed['mode']==mode] if not by_seed.empty else pd.DataFrame()
        if sub.empty:
            out.append({'mode':mode,'seeds':0,'status':'missing','mean_dmsfa_f1':None,
                        'mean_control_f1':None,'relative_gain_pct':None,'paired_mean_delta':None,
                        'ci95_low':None,'ci95_high':None,'paired_p_value':None})
            continue
        ci=summarize_difference(sub['paired_delta_full_minus_control'])
        mean_a=float(sub['dmsfa_cert_f1'].mean());mean_b=float(sub['comparison_cert_f1'].mean())
        out.append({'mode':mode,'seeds':len(sub),'status':('five-seed complete' if len(sub)==5 else 'partial'),
         'mean_dmsfa_f1':mean_a,'mean_control_f1':mean_b,
         'relative_gain_pct':100*(mean_a/mean_b-1) if mean_b else None,
         'paired_mean_delta':ci['mean'],'ci95_low':ci['ci_low'],'ci95_high':ci['ci_high'],
         'paired_p_value':ci['p_value'],
         'mean_control_features':float(sub['control_mean_features'].mean()),
         'mean_dmsfa_features':float(sub['dmsfa_mean_features'].mean()),
         'control_total_budget_violations':int(sub['control_resource_violations_total'].sum()),
         'dmsfa_total_budget_violations':int(sub['dmsfa_resource_violations_total'].sum())})
    sums=pd.DataFrame(out)
    sums.to_csv(dest/'paired_summary.csv',index=False)
    # Never report missing runs as null F1 zeros.
    lines=['# Fed-FeRe-style MLP vs DMSFA v4 — SAME-PROTOCOL VALIDATION AUDIT','',
      '**Not a faithful original Fed-FeRe reproduction. Held-out TEST untouched.**','',
      'All comparisons use identical E12 preprocessing/splits, MLP (39→64→32→34), balanced loss, optimizer,',
      'local epochs/rounds/seeds, and per-client certification BEFORE aggregation.','',
      '| Mode | Paired seeds | DMSFA local F1 | Control local F1 | Relative difference | 95% paired CI (absolute F1) | Resource violations (control) |',
      '|---|---:|---:|---:|---:|---|---:|']
    def fmt(v,n=5):return 'n/a' if v is None or pd.isna(v) else f'{v:.{n}f}'
    for r in out:
        ci=('not available' if r.get('ci95_low') is None else
            f"[{fmt(r['ci95_low'])}, {fmt(r['ci95_high'])}]")
        lines.append(f"| {r['mode']} | {r['seeds']} | {fmt(r.get('mean_dmsfa_f1'))} | {fmt(r.get('mean_control_f1'))} | {fmt(r.get('relative_gain_pct'),2)}% | {ci} | {r.get('control_total_budget_violations','n/a')} |")
    lines.extend(['','## Mode definitions',
      '- **native_threshold**: common Fed-FeRe-style chi-square threshold mask; **no new resource enforcement**; resource violations audited, common dense FedAvg.',
      '- **global_budget_cap**: same threshold mask capped to the most constrained client at each round; respects every simulated client budget but generally selects fewer features than full v4; common dense FedAvg.',
      '- **chi2_count_matched**: train-only chi-square feature ranking with EXACT DMSFA per-client/round feature counts and E12 mask-aware aggregation; **not the Fed-FeRe adaptive threshold algorithm**. Counts sourced from DMSFA selection history, not certificate outcomes.',
      '', '## Key protocol limitations',
      '- Fed-FeRe paper used a different dataset/client configuration and GRU; this is an MLP adaptation, not a reproduction.',
      '- Accuracy feedback and alpha calibration use local selection data, not certification; this differs from the old global-validation-feedback implementation.',
      '- E12 certification is local **pre-aggregation**; do not compare against global-union F1.',
      '- Five seed pairs do not prove the superiority of any method without checking paired uncertainty and protocol suitability.',
      '- Resource budgets are simulated; cost, energy, and network traffic are not physically measured.',
      '- The feature-count matched mode uses v4-derived selected-feature **counts**, which is informative matching but not an independent adaptive-threshold Fed-FeRe implementation.',
      '- No method may claim original Eq18 quality sufficiency solely from these results.',
      '',f"## Missing runs ({len(missing)})",''])
    lines.extend([f'- {x}' for x in missing] if missing else ['None for the requested modes and seeds.'])
    (dest/'FEDFERE_SAMEPROTOCOL_REPORT.md').write_text('\n'.join(lines)+'\n')
    try:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        if not by_seed.empty:
            fig,ax=plt.subplots(figsize=(8,4.8))
            seed_values=list(args.seeds)
            f=by_seed.drop_duplicates('seed').set_index('seed')
            xs=np.arange(len(seed_values))
            if set(seed_values).issubset(set(f.index)):
                ax.plot(xs,[f.loc[x,'dmsfa_cert_f1'] for x in seed_values],marker='o',label='DMSFA v4 (E12)')
            for mode in MODES:
                sub=by_seed.loc[by_seed['mode']==mode].set_index('seed')
                ys=[float(sub.loc[s,'comparison_cert_f1']) if s in sub.index else np.nan for s in seed_values]
                if any(np.isfinite(v) for v in ys):ax.plot(xs,ys,marker='o',label=mode)
            ax.set_xticks(xs,seed_values);ax.set_xlabel('Seed');ax.set_ylabel('Local certification Macro-F1');ax.set_title('Same-MLP validation only');ax.grid(alpha=.2);ax.legend(fontsize=8)
            fig.tight_layout();fig.savefig(dest/'F1_BY_SEED.png',dpi=160);plt.close(fig)
    except ImportError:pass
    print('===== FEDFERE-STYLE SAME-PROTOCOL VALIDATION REPORT =====',flush=True)
    print(sums.to_string(index=False,float_format=lambda x:f'{x:.5f}'),flush=True)
    print(f'Saved: {dest/"FEDFERE_SAMEPROTOCOL_REPORT.md"}',flush=True)
    if missing:print(f'INCOMPLETE: {len(missing)} missing method/seed pairs',flush=True)
    else:print('All requested modes/seeds found. VALIDATION ONLY.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,123,456,789,2026])
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--loss',choices=['standard','balanced'],default='balanced')
    p.add_argument('--reference-candidates',type=int,default=12)
    p.add_argument('--output-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_02/Results/FedFeRe_SameProtocol_MLP'))
    p.add_argument('--reference-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_12/Results/ControlledAblation_v4'))
    p.add_argument('--report-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_02/Reports/FedFeRe_SameProtocol_MLP'))
    report(p.parse_args())

if __name__=='__main__':main()
