#!/usr/bin/env python3
"""Read-only consolidation of completed E12 v4 runs into E6/E9 supporting evidence.

No training, no dataset access, no held-out TEST access, no mutation of E12.
This is *not* completion of the official E6 schedule-change or E9 wire-byte studies.
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

PROJECT = Path(__file__).resolve().parents[3]
VARIANTS = ('full','no_dynamic','no_mask_aware')
GROUPS = {'E6': ('full','no_dynamic'), 'E9': ('full','no_mask_aware')}
F1 = 'mean_independent_local_certification_macro_f1'
SELECTOR = 'mean_selection_time_seconds'

def must(cond, msg):
    if not cond: raise ValueError(msg)

def read_json(path):
    must(path.is_file(), f'Missing {path}')
    return json.loads(path.read_text())

def read_variant(root, seed, variant, rounds, epochs, cand, loss):
    folder=root / f'seed{seed}_{rounds}r_{epochs}e_{loss}_cand{cand}' / variant
    must((folder/'RUN_COMPLETE.txt').is_file(), f'Incomplete E12 arm: {folder}')
    must(not (folder/'RUN_INCOMPLETE.txt').exists(), f'Conflicting complete/incomplete markers: {folder}')
    summary=read_json(folder/'summary.json')
    manifest=read_json(folder/'manifest.json')
    must(summary.get('complete') is True, f'Incomplete summary: {folder}')
    must(manifest.get('variant')==variant, f'Wrong variant manifest: {folder}')
    cfg=manifest.get('config',{})
    for key, expected in [('seed',seed),('rounds',rounds),('epochs',epochs),('candidate_trainings',cand),('loss',loss)]:
        must(cfg.get(key)==expected, f'Protocol mismatch {key}: {folder} got {cfg.get(key)!r}, expected {expected!r}')
    rd=pd.read_csv(folder/'round_metrics.csv')
    must(len(rd)==rounds, f'Round count mismatch: {folder}')
    must(rd['round'].tolist()==list(range(1,rounds+1)), f'Round numbering mismatch: {folder}')
    must((rd['variant']==variant).all() and (rd['seed']==seed).all(),f'Round CSV wrong seed/variant: {folder}')
    for k in (F1,'global_union_macro_f1','mean_client_features','original_resource_violations','original_quality_successes',SELECTOR,'active_clients'):
        must(k in rd.columns and rd[k].notna().all(),f'Missing round metric {k}: {folder}')
    must(all(1<=x<=1e4 for x in rd.active_clients),f'Invalid active clients: {folder}')
    must(rd.active_clients.nunique()==1 and int(rd.active_clients.iloc[0])==int(manifest.get('clients',-1)),f'Client count mismatch: {folder}')
    must(abs(float(summary[F1])-float(rd.iloc[-1][F1]))<1e-7,f'Summary/round F1 mismatch: {folder}')
    raw=read_json(folder/'mask_history.json')
    mask={}
    for item in raw:
        must(item.get('variant')==variant,f'Mask variant mismatch: {folder}')
        r=int(item['round']); c=int(item['client']); f=item['features']
        must(1<=r<=rounds,f'Mask round out of range: {folder}')
        must(isinstance(f,list) and len(f)==len(set(f)),f'Malformed mask: {folder}')
        must((r,c) not in mask,f'Duplicate mask client-round: {folder} {r,c}')
        mask[r,c]=frozenset(map(str,f))
    cids=set(c for (r,c) in mask if r==1)
    must(len(cids)==manifest['clients'],f'Mask client count mismatch: {folder}')
    must(all(set(c for rr,c in mask if rr==r)==cids for r in range(1,rounds+1)), f'Missing mask client-rounds: {folder}')
    must(len(mask)==len(cids)*rounds,f'Incomplete mask history: {folder}')
    for r in range(1,rounds+1):
        mean_k=np.mean([len(mask[r,c]) for c in cids])
        must(abs(mean_k-float(rd.loc[rd['round']==r,'mean_client_features'].iloc[0]))<1e-6,
             f'Mask cardinality/round summary mismatch: {folder} r{r}')
    return {'folder':folder, 'summary':summary,'manifest':manifest,'round':rd,'mask':mask,'clients':cids}

def paired_stats(pairs):
    arr=np.array(pairs,dtype=float);n=len(arr)
    mu=float(arr.mean()) if n else math.nan
    if n>=2:
        half=float(t.ppf(.975,n-1)*arr.std(ddof=1)/math.sqrt(n))
        return mu, f'[{mu-half:+.5f}, {mu+half:+.5f}]'
    return mu,'Not estimable (fewer than two paired seeds)'

def paired_integrity(a,b,seed):
    ma=a['manifest'];mb=b['manifest']
    for field in ('clients','features','label_names','model_architecture','split','data'):
        must(ma.get(field)==mb.get(field),f'Paired input/model mismatch seed{seed}: {field}')
    for k,v in ma.get('config',{}).items():
        if k in ('variant','output_root','resume','device'): continue
        must(mb.get('config',{}).get(k)==v, f'Paired config mismatch seed{seed}: {k}')
    must(a['clients']==b['clients'],f'Paired client IDs differ seed{seed}')

def save_line_chart(df,x,y,hue,path,title,y_label):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('PLOT UNAVAILABLE: matplotlib not installed',file=sys.stderr);return
    fig,ax=plt.subplots(figsize=(7.5,4.5))
    for key,g in df.groupby(hue,sort=False):
        g=g.sort_values(x)
        ax.plot(g[x],g[y],marker='o',label=str(key))
    ax.set(xlabel='Federated round',ylabel=y_label,title=title)
    ax.legend();ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)

def e6_report(root,seeds,rounds,epochs,cand,loss,out):
    records=[]; transitions=[];final=[];rounds_rows=[]; missing=[]
    for seed in seeds:
        try:
            v={k:read_variant(root,seed,k,rounds,epochs,cand,loss) for k in GROUPS['E6']}
            paired_integrity(v['full'],v['no_dynamic'],seed)
        except (ValueError,OSError,KeyError) as ex:
            missing.append(f'seed={seed}: {ex}'); continue
        for variant,item in v.items():
            r=item['round']
            for _,rr in r.iterrows():
                rounds_rows.append({'seed':seed,'variant':variant,'round':int(rr['round']),
                    'cert_macro_f1':float(rr[F1]),'global_union_macro_f1':float(rr['global_union_macro_f1']),
                    'mean_features':float(rr['mean_client_features']),
                    'quality_successes':int(rr['original_quality_successes']),
                    'simulated_budget_violations':int(rr['original_resource_violations']),
                    'mean_selector_seconds':float(rr[SELECTOR])})
            final.append({'seed':seed,'variant':variant,'final_cert_macro_f1':float(r[F1].iloc[-1]),
                'final_features':float(r.mean_client_features.iloc[-1]),
                'wall_seconds':float(item['summary'].get('method_wall_seconds',float('nan'))),
                'all_round_quality_successes':int(item['summary']['all_round_quality_successes']),
                'all_round_budget_violations':int(item['summary']['all_round_resource_violations'])})
            for c in sorted(item['clients']):
                for rnd in range(2,rounds+1):
                    prev=item['mask'][rnd-1,c];cur=item['mask'][rnd,c]
                    added=len(cur-prev);removed=len(prev-cur);un=len(cur|prev)
                    transitions.append({'seed':seed,'variant':variant,'client':c,'round_from':rnd-1,'round_to':rnd,
                                        'changed':int(prev!=cur),'added':added,'removed':removed,
                                        'jaccard':float(len(prev&cur)/un if un else 1.0)})
    out.mkdir(parents=True,exist_ok=True)
    if not final:
        raise ValueError('E6 no complete matched E12 seed pairs. '+'; '.join(missing))
    f=pd.DataFrame(final);tr=pd.DataFrame(transitions);rr=pd.DataFrame(rounds_rows)
    f.to_csv(out/'E6_final_seed_metrics.csv',index=False)
    tr.to_csv(out/'E6_mask_transitions.csv',index=False)
    rr.to_csv(out/'E6_round_metrics.csv',index=False)
    pivot=f.pivot(index='seed',columns='variant',values='final_cert_macro_f1')
    delta=pivot.full-pivot.no_dynamic
    mu,ci=paired_stats(delta)
    s=tr.groupby('variant',sort=False).agg(transitions=('changed','size'),changed=('changed','sum'),
            total_added=('added','sum'),total_removed=('removed','sum'),mean_jaccard=('jaccard','mean'))
    means=f.groupby('variant',sort=False).agg(f1=('final_cert_macro_f1','mean'),feats=('final_features','mean'),wall=('wall_seconds','mean'),
                              qual=('all_round_quality_successes','sum'),viol=('all_round_budget_violations','sum'))
    graph=rr.groupby(['variant','round'],as_index=False).cert_macro_f1.mean()
    save_line_chart(graph,'round','cert_macro_f1','variant',out/'E6_macro_f1_by_round.png',
                    'E6 supporting evidence: v4 dynamic vs fixed mask','Independent client-cert Macro-F1')
    churn=tr.groupby(['variant','round_to'],as_index=False).changed.mean().rename(columns={'round_to':'round','changed':'fraction_changed'})
    save_line_chart(churn,'round','fraction_changed','variant',out/'E6_mask_change_fraction_by_round.png',
                    'E6 supporting evidence: client mask switching','Fraction of client masks changed')
    def line(k):
        a=means.loc[k];b=s.loc[k]
        return f"| `{k}` | {a.f1:.5f} | {a.feats:.2f} | {int(b.changed)}/{int(b.transitions)} | {int(b.total_added)} | {int(b.total_removed)} | {a.wall:.1f} | {int(a.qual)} | {int(a.viol)} |"
    msg=[ '# E6 — dynamic versus static feature masks: E12 v4 supporting analysis','',
      f'**Matched completed seeds:** {len(pivot)}/{len(seeds)} ({sorted(pivot.index.tolist())}).',
      f'**Protocol:** {rounds} rounds, {epochs} local epochs, {cand} candidate trainings, `{loss}` loss. Validation only.','',
      '| Arm | Final local-cert Macro-F1 | Final mean features | Changed masks | Features added | Features removed | Host wall s | Quality successes (all rounds) | Simulated violations |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|',line('full'),line('no_dynamic'),'',
      f'**Full − static paired final Macro-F1:** {mu:+.5f}; exploratory 95% Student-t CI {ci}.',
      'Paired differences by seed: '+', '.join(f'{seed}: {d:+.5f}' for seed,d in delta.items())+'.','',
      '**Interpretation:** E12 `full` reselects features each round; `no_dynamic` freezes a first-round mask selected under favorable advance knowledge of the minimum simulated budget over the horizon. The masks and selected feature count differ, so this is a policy-package comparison, not an isolated switching-only causal effect.','',
      '**Not yet a complete official E6 study:** E12 used its deterministic per-client resource/risk schedules, but did not pre-register and isolate external resource/attack-risk shocks at particular rounds or measure adaptation delay/switching overhead separately. Mask switching is evidence of dynamics, not of causal response to a controlled intervention.','',
      'Host wall includes candidate training and other work; simulated budgets are not IoT CPU/RAM/energy. Neither held-out TEST nor deployed devices are used. No Eq18 minimum-sufficiency guarantee.','',
      '### Output files', '- `E6_mask_transitions.csv` — each client adjacent-round Jaccard, added/removed counts',
      '- `E6_round_metrics.csv` — round-by-round local certification and proxy budgets',
      '- `E6_final_seed_metrics.csv` — paired endpoint metrics',
      '- `E6_macro_f1_by_round.png` and `E6_mask_change_fraction_by_round.png` — supporting figures',
      '', '### Missing requested data',*(('- '+x for x in missing) if missing else ['None.']), '']
    (out/'E6_SUPPORTING_REPORT.md').write_text('\n'.join(msg))
    print(f'E6 matched seeds {len(pivot)}/{len(seeds)}; dynamic masks changed {int(s.loc["full","changed"])}/{int(s.loc["full","transitions"])}; dynamic − static F1={mu:+.5f} CI={ci}')
    print('E6 REPORT:',out/'E6_SUPPORTING_REPORT.md')
    return len(pivot),missing

def e9_report(root,seeds,rounds,epochs,cand,loss,out):
    final=[];round_rows=[];missing=[]; maskdiff=[]
    for seed in seeds:
        try:
            v={k:read_variant(root,seed,k,rounds,epochs,cand,loss) for k in GROUPS['E9']}
            paired_integrity(v['full'],v['no_mask_aware'],seed)
        except (ValueError,OSError,KeyError) as ex:
            missing.append(f'seed={seed}: {ex}');continue
        for variant,item in v.items():
            for _,rr in item['round'].iterrows():
                round_rows.append({'seed':seed,'variant':variant,'round':int(rr['round']),
                    'cert_macro_f1':float(rr[F1]), 'global_union_macro_f1':float(rr['global_union_macro_f1']),
                    'mean_features':float(rr['mean_client_features']), 'quality_successes':int(rr['original_quality_successes']),
                    'simulated_budget_violations':int(rr['original_resource_violations'])})
            final.append({'seed':seed,'variant':variant,'final_cert_macro_f1':float(item['round'][F1].iloc[-1]),
                          'global_union_f1':float(item['round']['global_union_macro_f1'].iloc[-1]),
                          'mean_features':float(item['round']['mean_client_features'].iloc[-1]),
                          'wall_seconds':float(item['summary'].get('method_wall_seconds',float('nan'))),
                          'quality_successes_all_rounds':int(item['summary']['all_round_quality_successes']),
                          'simulated_budget_violations_all_rounds':int(item['summary']['all_round_resource_violations'])})
        for rnd in range(1,rounds+1):
            for client in sorted(v['full']['clients']):
                m1=v['full']['mask'][rnd,client];m2=v['no_mask_aware']['mask'][rnd,client]
                maskdiff.append({'seed':seed,'round':rnd,'client':client,'masks_differ':int(m1!=m2)})
    if not final:raise ValueError('E9 no complete matched E12 seed pairs. '+'; '.join(missing))
    out.mkdir(parents=True,exist_ok=True)
    f=pd.DataFrame(final);r=pd.DataFrame(round_rows);d=pd.DataFrame(maskdiff)
    f.to_csv(out/'E9_final_seed_metrics.csv',index=False);r.to_csv(out/'E9_round_metrics.csv',index=False)
    d.to_csv(out/'E9_mask_differences.csv',index=False)
    pivot=f.pivot(index='seed',columns='variant',values='final_cert_macro_f1')
    delta=pivot.full-pivot.no_mask_aware;mu,ci=paired_stats(delta)
    summary=f.groupby('variant',sort=False).agg(f1=('final_cert_macro_f1','mean'),union=('global_union_f1','mean'),
        features=('mean_features','mean'),wall=('wall_seconds','mean'),quality=('quality_successes_all_rounds','sum'),
        viol=('simulated_budget_violations_all_rounds','sum'))
    graph=r.groupby(['variant','round'],as_index=False).cert_macro_f1.mean()
    save_line_chart(graph,'round','cert_macro_f1','variant',out/'E9_cert_macro_f1_by_round.png',
                    'E9 supporting evidence: mask-aware vs dense FedAvg','Independent client-cert Macro-F1')
    def line(v):
        z=summary.loc[v]
        return f'| `{v}` | {z.f1:.5f} | {z.union:.5f} | {z.features:.2f} | {z.wall:.1f} | {int(z.quality)} | {int(z.viol)} |'
    msg=['# E9 — mask-aware versus dense aggregation: E12 v4 supporting analysis','',
         f'**Matched completed seeds:** {len(pivot)}/{len(seeds)} ({sorted(pivot.index.tolist())}).',
         f'**Protocol:** {rounds} rounds, {epochs} local epochs, {cand} candidates; same v4 model and masked 39-input tensors; validation only.','',
         '| Arm | Final local-cert Macro-F1 | Global union F1 (optimistic) | Mean features | Method wall s | Quality successes (all rounds) | Simulated violations |',
         '|---|---:|---:|---:|---:|---:|---:|',line('full'),line('no_mask_aware'),'',
         f'**Mask-aware (`full`) − dense FedAvg (`no_mask_aware`) paired final Macro-F1:** {mu:+.5f}; exploratory 95% t-CI {ci}.',
         'Paired differences by seed: '+', '.join(f'{seed}: {di:+.5f}' for seed,di in delta.items())+'.','',
         f'Feature masks differed between the two regimes in **{int(d.masks_differ.sum())}/{len(d)}** matching client-rounds. Since global states diverge, downstream masks may also diverge: do not interpret the paired effect as an isolated one-step aggregator weight effect.','',
         '**Implementation comparison:** `full` uses v4 input-row mask-aware FC1 parameter aggregation while `no_mask_aware` uses ordinary same-dimensional sample-weighted FedAvg. Both retain masked local inputs and dense, shape-compatible 39-input MLP state tensors; there is no averaging of incompatible tensor shapes.','',
         '**Not yet a complete official E9 study:** E12 does not log the aggregation operator’s isolated execution time or actual serialized per-round upload/download volumes. Whole-method wall time is not isolated aggregation time. No measured network traffic or energy. Communication benefits must not be claimed from this report. The design also does not include a distinct third aggregation baseline beyond the two E12 arms.','',
         'Held-out TEST untouched. No original Eq18 proof and no Fed-FeRe head-to-head in E9.','',
         '### Output files','- `E9_final_seed_metrics.csv` and `E9_round_metrics.csv` — matched endpoint and convergence metrics',
         '- `E9_mask_differences.csv` — descriptive same-round mask differences','- `E9_cert_macro_f1_by_round.png` — convergence plot',
         '', '### Missing requested data',*(('- '+x for x in missing) if missing else ['None.']), '']
    (out/'E9_SUPPORTING_REPORT.md').write_text('\n'.join(msg))
    print(f'E9 matched seeds {len(pivot)}/{len(seeds)}; mask-aware − FedAvg F1={mu:+.5f} CI={ci}; masks disagree {int(d.masks_differ.sum())}/{len(d)}')
    print('E9 REPORT:',out/'E9_SUPPORTING_REPORT.md')
    return len(pivot),missing

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=PROJECT)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,123,456,789,2026])
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--candidate-trainings',type=int,default=12)
    p.add_argument('--loss',default='balanced')
    p.add_argument('--strict',action='store_true',help='Refuse incomplete five-seed output')
    a=p.parse_args(argv)
    root=a.project/'DMSFA_Experiments/Experiment_12/Results/ControlledAblation_v4'
    must(root.exists(),f'E12 result root missing: {root}')
    e6=a.project/'DMSFA_Experiments/Experiment_06/Reports/E12_v4_Supporting'
    e9=a.project/'DMSFA_Experiments/Experiment_09/Reports/E12_v4_Supporting'
    n6,m6=e6_report(root,a.seeds,a.rounds,a.epochs,a.candidate_trainings,a.loss,e6)
    n9,m9=e9_report(root,a.seeds,a.rounds,a.epochs,a.candidate_trainings,a.loss,e9)
    if m6 or m9:
        print('INCOMPLETE: E12 source arms missing; reports contain available matched pairs only.',file=sys.stderr)
        if a.strict: raise SystemExit(2)
    else:print('PASS: All requested E12 pairs read. No training or held-out TEST access.')

if __name__=='__main__':main()
