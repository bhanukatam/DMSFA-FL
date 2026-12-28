#!/usr/bin/env python3
"""Summarize completed v4 E12 ablations; refuses to treat partials as data."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from scipy.stats import t

CODE=Path(__file__).resolve().parent
PROJECT=CODE.parents[2]
VARIANTS=['full','no_resource','no_risk','no_dynamic','no_mask_aware','no_cost_preference']

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_12/Results/ControlledAblation_v4'))
    p.add_argument('--rounds',type=int,default=2)
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--candidate-trainings',type=int,default=6)
    p.add_argument('--loss',default='balanced')
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    a=p.parse_args()
    root=Path(a.output_root);results=[];missing=[]
    for seed in a.seeds:
        run=root/f'seed{seed}_{a.rounds}r_{a.epochs}e_{a.loss}_cand{a.candidate_trainings}'
        for variant in VARIANTS:
            sub=run/variant
            if not (sub/'RUN_COMPLETE.txt').is_file() or not (sub/'summary.json').is_file():
                missing.append(f'seed{seed}:{variant}')
                continue
            d=json.loads((sub/'summary.json').read_text())
            if not d.get('complete') or d.get('active_clients',0)<1:
                missing.append(f'seed{seed}:{variant}(invalid)')
                continue
            results.append({'seed':seed,**d})
    report_dir=PROJECT/'DMSFA_Experiments/Experiment_12/Reports/ControlledAblation_v4'
    report_dir.mkdir(parents=True,exist_ok=True)
    marker=f'{a.rounds}r_{a.epochs}e_cand{a.candidate_trainings}_seeds'+('-'.join(map(str,a.seeds)))
    csv=report_dir/f'E12_{marker}.csv';md=report_dir/f'E12_{marker}.md'
    if results:
        frame=pd.DataFrame(results)
        frame.to_csv(csv,index=False)
        display=frame.groupby('variant',sort=False).agg(
            seeds=('seed','nunique'),
            local_f1=('mean_independent_local_certification_macro_f1','mean'),
            worst_client_f1=('worst_client_certification_macro_f1','mean'),
            global_union_f1=('global_union_macro_f1','mean'),
            mean_features=('mean_client_features','mean'),
            violations=('all_round_resource_violations','sum'),
            quality_successes=('all_round_quality_successes','sum'),
            wall_seconds=('method_wall_seconds','mean'))
        display=display.reindex([x for x in VARIANTS if x in display.index])
        rows=display.reset_index().round(5).to_markdown(index=False)
    else:
        frame=pd.DataFrame();rows='No completed variants found.'
    paired=[]
    if not frame.empty:
        pivot=frame.pivot_table(index='seed',columns='variant',values='mean_independent_local_certification_macro_f1',aggfunc='first')
        for variant in VARIANTS[1:]:
            if variant not in pivot or 'full' not in pivot:continue
            pair=pivot[['full',variant]].dropna();n=len(pair)
            if n<1:continue
            delta=pair[variant]-pair['full']
            ci='not available (fewer than 2 seeds)'
            if n>=2:
                err=float(delta.std(ddof=1)/n**.5*t.ppf(.975,n-1))
                ci=f'[{delta.mean()-err:+.5f},{delta.mean()+err:+.5f}]'
            paired.append(f'| {variant} | {n} | {delta.mean():+.5f} | {ci} |')
    lines=[f'# E12 — controlled v4 ablation results ({marker})','',
       f'**Completed variants:** {len(results)} / {len(a.seeds)*len(VARIANTS)}. '+('INCOMPLETE.' if missing else 'All variants executed.'),
       '**Interpretation:** exploratory validation; not final TEST and not original Eq(18) theoretical minimum-sufficiency validation.','',
       '## Means of independently certified client-local results','',rows,'',
       'The full method is re-run under exactly this protocol; historical v4 results with different candidate budgets or round counts are not used as a control.','',
       '## Paired change from full DMSFA-FL v4 (ablation − full)','',
       '| Ablation | Paired seeds | Mean Δ Macro-F1 | Student-t 95% CI (absolute Δ) |','|---|---:|---:|---|',
       *(paired or ['| No pairs | — | — | — |']),'',
       '### Missing or unfinished', '',*(('- '+v for v in missing) if missing else ['None for requested seeds.']), '',
       '### Key constraints and caveats','',
       '- All arms use identical initial model architecture, training split, local training seeds, loss and certification protocol.',
       '- `no_resource` allows infeasible masks intentionally; original resource-policy violations are separately counted.',
       '- `no_risk` uses a fixed neutral selection risk 0.5; independent certification still checks original risk-dependent thresholds.',
       '- `no_dynamic` has favorable advance knowledge of the simulated minimum resource cap over the fixed horizon; its mask stays fixed.',
       '- `no_mask_aware` uses valid full-dimension dense FedAvg with masked client inputs.',
       '- `no_cost_preference` removes only v4 feature-cost regularization. It is NOT full removal of the manuscript’s Eq(18) minimum-sufficiency search.',
       '- Five separate matched seeds (and uncertainty intervals) should be included before causal statistical claims.',
       '- The held-out test dataset is not accessed. Absolute quality thresholds must be reported even when none are satisfied.',
       '- Physical IoT inference/network/energy overhead remains outside this experiment.']
    md.write_text('\n'.join(lines)+'\n')
    print('\n===== E12 CONTROLLED ABLATION SUMMARY =====',flush=True)
    print(rows,flush=True)
    print(f'Completed: {len(results)}/{len(a.seeds)*len(VARIANTS)}',flush=True)
    if missing:print('MISSING:',', '.join(missing),flush=True)
    print('REPORT:',md,flush=True)
    print('CSV:',csv,flush=True)
    print('VALIDATION ONLY. Do not interpret as held-out TEST or original Eq18 ablation.',flush=True)

if __name__=='__main__':main()
