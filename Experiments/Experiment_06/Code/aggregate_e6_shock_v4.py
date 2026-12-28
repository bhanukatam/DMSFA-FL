#!/usr/bin/env python3
"""Strict matched 4-arm E6 simulated-shock consolidation, no training or TEST access."""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ARMS=('dynamic_control','dynamic_shock','static_control','static_shock')


def ci(values):
    values=np.asarray(values,dtype=float)
    if len(values)<2:return 'not estimable (one complete seed)'
    from scipy.stats import t
    half=float(t.ppf(.975,len(values)-1)*values.std(ddof=1)/math.sqrt(len(values)))
    return f'[{values.mean()-half:+.5f}, {values.mean()+half:+.5f}] (exploratory)'


def one_dir(root,arm,seed,r,e,c,start,end,factor):
    variant='full' if arm.startswith('dynamic') else 'no_dynamic'
    return root/f'shock_r{start}to{end}_f{round(factor*100):02d}'/arm/f'seed{seed}_{r}r_{e}e_balanced_cand{c}'/variant


def featureset(history):
    return {(int(v['round']),int(v['client'])):frozenset(v['features']) for v in history}


def run(args):
    root=Path(args.output_root);out=Path(args.report_dir)
    out.mkdir(parents=True,exist_ok=True)
    finals=[];detail=[];rounds=[];transitions=[];missing=[];pre_differences=[];matching=[]
    for seed in args.seeds:
        data={};paths={};configurations=[]
        for arm in ARMS:
            path=one_dir(root,arm,seed,args.rounds,args.epochs,args.candidate_trainings,
                         args.shock_start,args.shock_end,args.shock_factor)
            if not (path/'RUN_COMPLETE.txt').is_file():
                missing.append({'seed':seed,'arm':arm,'path':str(path)});continue
            manifest=json.loads((path/'manifest.json').read_text())
            study=manifest.get('E6_controlled_study',{})
            if study.get('arm')!=arm or study.get('shock_start_round')!=args.shock_start or study.get('shock_end_round')!=args.shock_end or abs(study.get('shock_factor',0)-args.shock_factor)>1e-8:
                raise ValueError(f'Control mismatch in {path}')
            expected='full' if arm.startswith('dynamic') else 'no_dynamic'
            if manifest.get('variant')!=expected:raise ValueError(f'Incorrect underlying engine in {path}')
            data[arm]={
                'summary':json.loads((path/'summary.json').read_text()),
                'round':pd.read_csv(path/'round_metrics.csv'),
                'client':pd.read_csv(path/'client_round_metrics.csv'),
                'history':featureset(json.loads((path/'mask_history.json').read_text())),
                'manifest':manifest,
            }
            paths[arm]=path
            configurations.append((tuple(manifest.get('features',[])),tuple(manifest.get('label_names',[])),int(manifest['clients']),manifest['config']['seed'],manifest['config']['rounds'],manifest['config']['epochs'],manifest['config']['candidate_trainings']))
        if len(data)!=4:continue
        if len(set(configurations))!=1:raise ValueError(f'Cross-arm schema/protocol mismatch at seed {seed}')
        # Exact same source splits, same per-round TRAIN seed, same first model seed.
        cl=int(data['dynamic_control']['manifest']['clients'])
        for arm in ARMS:
            rounds_arm=data[arm]['round'];clients_arm=data[arm]['client'];history=data[arm]['history']
            if len(rounds_arm)!=args.rounds or len(clients_arm)!=cl*args.rounds or len(history)!=cl*args.rounds:
                raise ValueError(f'Incomplete metrics or masks for {seed}/{arm}')
            for _,row in rounds_arm.iterrows():
                rounds.append({'seed':seed,'arm':arm,**row.to_dict()})
            end_rec=rounds_arm.sort_values('round').iloc[-1]
            finals.append({'seed':seed,'arm':arm,'final_f1':float(end_rec['mean_independent_local_certification_macro_f1']),
                 'final_features':float(end_rec['mean_client_features']),
                 'quality_passes':float(clients_arm['absolute_quality_met'].sum()),
                 'budget_violations':float(clients_arm['original_budget_violation'].sum()),
                 'host_wall_seconds':float(data[arm]['summary']['method_wall_seconds'])})
            for cid in range(cl):
                for rnd in range(2,args.rounds+1):
                    a=history[rnd-1,cid];b=history[rnd,cid]
                    transitions.append({'seed':seed,'arm':arm,'client':cid,'round':rnd,
                         'changed':int(a!=b),'added':len(b-a),'removed':len(a-b),
                         'size_delta':len(b)-len(a),'jaccard':len(a&b)/len(a|b) if a|b else 1.})
        for strategy in ('dynamic','static'):
            cdata=data[f'{strategy}_control'];sdata=data[f'{strategy}_shock']
            for rnd in range(1,args.rounds+1):
                cnt=sum(cdata['history'][rnd,cid]!=sdata['history'][rnd,cid] for cid in range(cl))
                matching.append({'seed':seed,'strategy':strategy,'round':rnd,'different_client_masks':cnt,
                    'fraction_different_client_masks':cnt/cl})
                if rnd<args.shock_start and cnt:
                    pre_differences.append((seed,strategy,rnd,cnt))
                cc=cdata['client'][cdata['client']['round']==rnd].set_index('client')
                ss=sdata['client'][sdata['client']['round']==rnd].set_index('client')
                for cid in range(cl):
                    detail.append({'seed':seed,'strategy':strategy,'round':rnd,'client':cid,
                       'control_features':int(cc.loc[cid,'selected_features']),
                       'shock_features':int(ss.loc[cid,'selected_features']),
                       'delta_features':int(ss.loc[cid,'selected_features'])-int(cc.loc[cid,'selected_features']),
                       'control_cert_f1':float(cc.loc[cid,'certification_macro_f1']),
                       'shock_cert_f1':float(ss.loc[cid,'certification_macro_f1']),
                       'delta_cert_f1':float(ss.loc[cid,'certification_macro_f1'])-float(cc.loc[cid,'certification_macro_f1']),
                       'control_budget':float(cc.loc[cid,'original_resource_budget']),
                       'shock_budget':float(ss.loc[cid,'original_resource_budget'])})
    complete=sorted(set(x['seed'] for x in finals))
    dfin=pd.DataFrame(finals);drnd=pd.DataFrame(rounds);dtrans=pd.DataFrame(transitions);dmatch=pd.DataFrame(matching);ddiff=pd.DataFrame(detail)
    if dfin.empty:
        (out/'E6_SHOCK_REPORT.md').write_text('# E6 — incomplete\nNo complete matched seed groups.\n')
        print('E6 complete groups 0/'+str(len(args.seeds))+'; missing arms='+str(len(missing)),flush=True)
        return len(args.seeds)==0
    for fname,df in [('E6_seed_arm_endpoints.csv',dfin),('E6_round_curves.csv',drnd),
                     ('E6_mask_transitions.csv',dtrans),('E6_shock_vs_control.csv',ddiff),
                     ('E6_mask_comparisons.csv',dmatch)]:
        df.to_csv(out/fname,index=False)
    (out/'E6_missing_arms.json').write_text(json.dumps(missing,indent=2))
    means=dfin.groupby('arm').agg(f1=('final_f1','mean'),features=('final_features','mean'),
                wall=('host_wall_seconds','mean'),quality=('quality_passes','sum'),
                violations=('budget_violations','sum'))
    pivot=dfin.pivot(index='seed',columns='arm',values='final_f1')
    dynamic_shock_cost=pivot['dynamic_shock']-pivot['dynamic_control']
    static_shock_cost=pivot['static_shock']-pivot['static_control']
    dod=dynamic_shock_cost-static_shock_cost
    mask_at_shock=dmatch[(dmatch.strategy=='dynamic')&(dmatch['round']==args.shock_start)]
    features_at_shock=ddiff[(ddiff.strategy=='dynamic')&(ddiff['round']==args.shock_start)]
    rec=ddiff[(ddiff.strategy=='dynamic')&(ddiff['round']==args.shock_end+1)]
    no_pre=len(pre_differences)==0
    lines=['# E6 — controlled simulated resource shock, v4 (VALIDATION ONLY)','',
      f'Complete matched seeds: **{len(complete)}/{len(args.seeds)}**; requested: {args.seeds}; missing arms: **{len(missing)}**.',
      f'Simulated availability multiplied by **{args.shock_factor:.2f}×** during rounds **{args.shock_start}–{args.shock_end}** in shock arms; control arms use original E12 schedule.',
      f'{args.rounds} FL rounds, {args.epochs} local epochs, {args.candidate_trainings} candidate trainings; risk schedule unchanged. TEST never read.','',
      '| Arm | Final independent local-cert Macro-F1 | Final mean features | Method host wall s | Quality successes across rounds | Simulated budget violations |',
      '|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        r=means.loc[arm]
        lines.append(f'| {arm} | {r.f1:.5f} | {r.features:.2f} | {r.wall:.1f} | {int(r.quality)} | {int(r.violations)} |')
    lines+=['',f'**Matched dynamic shock minus control**, final local certification Macro-F1: {dynamic_shock_cost.mean():+.5f}; CI {ci(dynamic_shock_cost)}.',
       f'**Matched static shock minus control**, final Macro-F1: {static_shock_cost.mean():+.5f}; CI {ci(static_shock_cost)}.',
       f'**Difference of paired changes** (dynamic minus static): {dod.mean():+.5f}; CI {ci(dod)}.',
       '',f'Immediate shock-onset selected-mask divergence, dynamic shock vs control: **{int(mask_at_shock.different_client_masks.sum())}/{len(mask_at_shock)*int(data["dynamic_control"]["manifest"]["clients"])} client cases**.',
       f'At shock onset, dynamic shock − dynamic control mean selected features: **{features_at_shock.delta_features.mean():+.2f}**.',
       f'At first recovery round, dynamic shock − dynamic control mean selected features: **{rec.delta_features.mean():+.2f}**.',
       f'Pre-shock matched masks across shock/control arms: **{"identical" if no_pre else "NOT identical"}** (difference records: {len(pre_differences)}).',
       '', '## Round-by-round response',
       '| Round | Dynamic control F1 | Dynamic shock F1 | Control features | Shock features | Client masks different at same round |',
       '|---:|---:|---:|---:|---:|---:|']
    rr=drnd[drnd.arm.isin(['dynamic_control','dynamic_shock'])].groupby(['arm','round']).agg(
        f1=('mean_independent_local_certification_macro_f1','mean'),k=('mean_client_features','mean'))
    for rnd in range(1,args.rounds+1):
        c=rr.loc['dynamic_control',rnd];s=rr.loc['dynamic_shock',rnd]
        match=dmatch[(dmatch.strategy=='dynamic')&(dmatch['round']==rnd)].different_client_masks
        lines.append(f'| {rnd} | {c.f1:.5f} | {s.f1:.5f} | {c.k:.2f} | {s.k:.2f} | {int(match.sum())}/{len(match)*int(data["dynamic_control"]["manifest"]["clients"])} |')
    lines+=['','## Interpretation boundaries',
       '- This is a controlled **simulated resource shock**: CPU, memory, energy, bandwidth input fractions are changed together; no physical client or real resource measurements.',
       '- The original E12 v4 feature selector, MLP, loss, risk schedule, local training and mask-aware aggregation are reused unchanged. Only simulated resource inputs are altered.',
       '- Both static arms select their first-round masks under an intentionally conservative **known future shocked-budget minimum** and freeze them. This is an oracle static comparator; it is not a deployment-realistic forecasting method.',
       '- The dynamic-vs-static comparison remains a **policy package** comparison; selected feature counts, training costs and global model trajectories differ.',
       '- Paired shocked-vs-control changes within each strategy are stronger intervention evidence, but neither validates Eq18 mathematical optimality nor guarantees absolute quality.',
       '- Mask switching does not itself establish that the quality target is met or that physical switching overhead is low. Method wall time includes all selector retraining.',
       '- This study uses federation and independent client certification; the held-out TEST is never accessed. No original Fed-FeRe/≥10% claim.']
    if not no_pre:lines+=['','**WARNING: Pre-shock masks differed between matched arms; causal interpretation requires investigating nondeterminism or protocol differences.**',str(pre_differences[:10])]
    if missing:lines+=['','## Missing arms',*['- '+str(x) for x in missing]]
    (out/'E6_SHOCK_REPORT.md').write_text('\n'.join(lines)+'\n')
    for val,name,ylabel in [('mean_client_features','E6_resource_shock_features.png','Mean selected features'),('mean_independent_local_certification_macro_f1','E6_resource_shock_quality.png','Client certification Macro-F1')]:
        fig,ax=plt.subplots(figsize=(8,4.6))
        for arm in ARMS:
            subset=drnd[drnd.arm==arm].groupby('round',as_index=False)[val].mean()
            ax.plot(subset['round'],subset[val],marker='o',label=arm)
        ax.axvspan(args.shock_start-.45,args.shock_end+.45,alpha=.15,label='Shock rounds')
        ax.set(xlabel='Federated round',ylabel=ylabel,title='E6 — simulated resource shock and recovery')
        ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2);fig.tight_layout()
        fig.savefig(out/name,dpi=160);plt.close(fig)
    print(f'E6 controlled-shock groups {len(complete)}/{len(args.seeds)}, missing arms={len(missing)}, pre-shock mask differences={len(pre_differences)}',flush=True)
    print('FINAL:',means[['f1','features','violations']].to_string(),flush=True)
    print('REPORT:',out/'E6_SHOCK_REPORT.md',flush=True)
    return not missing and no_pre


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',default=str(Path(__file__).resolve().parents[3]/'DMSFA_Experiments/Experiment_06/Results/ControlledShock_v4'))
    p.add_argument('--report-dir',required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[42])
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--candidate-trainings',type=int,default=6)
    p.add_argument('--shock-start',type=int,default=2)
    p.add_argument('--shock-end',type=int,default=2)
    p.add_argument('--shock-factor',type=float,default=.55)
    args=p.parse_args(argv)
    if not run(args):raise SystemExit(2)

if __name__=='__main__':main()
