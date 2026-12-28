#!/usr/bin/env python3
"""DEV-only follow-up to Automatic_Resource.py. E2: equal absolute quality
thresholds, bounded subset search with each method's frozen original mask as
starting universe. Report infeasible search outcomes and paired costs ONLY on
common successful cases. E4: host headroom and compact CPU calibration, five
prespecified synthetic service demands relative to measured full model capacity.
No feature count prescribed as resource budget; no actual concurrent stress load,
physical bandwidth/energy certificate, training changes or AUDIT/TEST scores.
"""
import argparse,json,time,platform
from pathlib import Path
import numpy as np,pandas as pd,torch
import DMSFA_V10_E2_E4_Automatic_Resource as ar
fl,v9,ef,compact,e1=ar.fl,ar.v9,ar.ef,ar.compact,ar.e1
TARGETS=(.54,.57,.60,.63,.66)
DEMAND=(.125,.25,.5,1.,1.5)
PROPOSED='DMSFA_V10'

def quality_choice(scores,q):
    good=[k for k in scores if scores[k]>=q]
    if good:return min(good,key=lambda k:(len(k),-scores[k],k)),True
    return min(scores,key=lambda k:(-scores[k],len(k),k)),False

def anchor(cal,snap,clients):
    full=cal.loc[cal.k==fl.D,'cpu_s_row'].item()
    assert full>0 and clients>0
    if snap['cpu_headroom_cores']<=0:raise RuntimeError('No reference CPU headroom; capture again under normal idle conditions')
    return snap['cpu_headroom_cores']/clients/full

def e2(a,ds,out):
    rows=[];src={}
    for seed in a.seeds:
        for method,name,cp,gp in ar.entries(a.root,seed):
            src[str(cp)]=e1.sha(cp);src[str(gp)]=e1.sha(gp)
            ck=torch.load(cp,map_location='cpu',weights_only=True);g=pd.read_csv(gp)
            if 'method' in g:g=g[g.method==name]
            g=g[g.phase==5].sort_values('client');assert g.client.tolist()==list(range(fl.K))
            for row in g.itertuples():
                c=int(row.client);x,y,rank=ds[c];heads=ck.get('heads',[]);net=fl.model({**ck['shared'],**heads[c]} if len(heads) else ck['shared']).eval()
                orig=ef.parse(row.mask);assert len(orig)==row.features
                t=time.perf_counter();pool=ar.prune_pool(orig,rank);sc=v9.scores(net,x,y,pool);secs=time.perf_counter()-t
                assert np.isclose(sc[orig],row.dev_f1,atol=1e-8,rtol=0),(seed,method,c)
                for q in TARGETS:
                    k,passed=quality_choice(sc,q);cost=compact.cost(net,len(k));rows.append(dict(seed=seed,method=method,client=c,target=q,pass_dev=int(passed),status='sufficient_DEV' if passed else 'quality_deficient_fallback',features=len(k),mask=ef.serial(k),dev_f1=sc[k],max_candidate_dev=max(sc.values()),original_features=len(orig),candidate_count=len(pool),shared_search_seconds=secs,**cost))
            print('E2',seed,method,'clients complete',flush=True)
            pd.DataFrame(rows).to_csv(out/'CLIENT_TARGETS.csv',index=False)
    d=pd.DataFrame(rows);good=d[d.pass_dev==1];keys=['target','method'];s=d.groupby(keys).agg(cases=('client','size'),passes=('pass_dev','sum'),mean_f1_including_fallback=('dev_f1','mean'))
    s=s.join(good.groupby(keys)[['features','mac_row','model_bytes','storage_bytes','input_bytes_row']].mean().add_prefix('successful_mean_'));s['pass_pct']=100*s.passes/s.cases;s.to_csv(out/'SUMMARY.csv')
    # Paired comparison, same seed/client/target where BOTH reached target.
    z=d[d.method==PROPOSED];pair=[]
    for method in sorted(set(d.method)-{PROPOSED}):
        j=z.merge(d[d.method==method],on=['seed','client','target'],suffixes=('_d','_b'),validate='one_to_one')
        for q,t in j.groupby('target'):
            b=t[(t.pass_dev_d==1)&(t.pass_dev_b==1)]
            r=dict(target=q,baseline=method,total=len(t),both_pass=len(b),dmsfa_only_pass=int(((t.pass_dev_d==1)&(t.pass_dev_b==0)).sum()),baseline_only_pass=int(((t.pass_dev_d==0)&(t.pass_dev_b==1)).sum()),neither_pass=int(((t.pass_dev_d==0)&(t.pass_dev_b==0)).sum()))
            for field in ('features','mac_row','storage_bytes','input_bytes_row'):
                u=b[field+'_d'].mean();v=b[field+'_b'].mean();r[field+'_dmsfa']=u;r[field+'_baseline']=v;r[field+'_saving_pct']=100*(1-u/v) if len(b) and v>0 else np.nan
            pair.append(r)
    p=pd.DataFrame(pair);p.to_csv(out/'PAIRED_COMMON_SUCCESS.csv',index=False)
    (out/'SOURCES.json').write_text(json.dumps(src,indent=2))
    print('\n=== E2 COMMON QUALITY TARGETS (DEV) ===\n',s.to_string());print('\n=== E2 PAIRED AT Q=.60; positive saving is lower cost ===\n',p[np.isclose(p.target,.60)][['baseline','both_pass','dmsfa_only_pass','baseline_only_pass','neither_pass','features_dmsfa','features_baseline','features_saving_pct','mac_row_saving_pct','storage_bytes_saving_pct']].to_string(index=False))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for field,label in [('pass_pct','DEV quality target reached (% of cases)'),('successful_mean_features','Selected features (successful cases only)')]:
        ax=s[field].unstack('method').plot.bar(figsize=(13,5));ax.set_ylabel(label);ax.set_xlabel('Common absolute Macro-F1 target');ax.legend(fontsize=7,ncol=2);ax.figure.tight_layout();ax.figure.savefig(out/(field+'.png'),dpi=160);plt.close(ax.figure)

def e4(a,ds,manifest,out):
    torch.manual_seed(42);cal=ar.calibrate(fl.Net().eval(),a.repeats).sort_values('k');cal['raw_cpu_s_row']=cal.cpu_s_row
    # Conservative monotone envelope avoids admitting a higher cardinality on
    # a noisy timing dip. This is a calibrated proxy, not a worst-case guarantee.
    cal['cpu_s_row']=np.maximum.accumulate(cal.cpu_s_row.to_numpy());cal.to_csv(out/'CALIBRATION.csv',index=False)
    reference=ar.monitor();rate0=anchor(cal,reference,a.concurrent_clients)
    demands=[(f'L{i+1}',m,rate0*m) for i,m in enumerate(DEMAND)]
    (out/'DEMAND.json').write_text(json.dumps(dict(reference_monitor=reference,full_model_capacity_rows_s_per_client=rate0,demands=[dict(level=n,multiplier=m,rows_s=r) for n,m,r in demands]),indent=2));print('Reference modeled full-model rows/s/client',rate0,'demands',demands,flush=True)
    rows=[];sources={};snaps=[]
    for seed in a.seeds:
        v,_,_=e1.paths(a.root,seed);cp=v/'FINAL.pt';assert e1.sha(cp)==manifest['files'][str(cp)];sources[str(cp)]=e1.sha(cp);ck=torch.load(cp,map_location='cpu',weights_only=True)
        for c,(x,y,rank) in enumerate(ds):
            net=fl.model({**ck['shared'],**ck['heads'][c]}).eval();snap=ar.monitor();snaps.append(dict(seed=seed,client=c,**snap));q,_=fl.risk_budget(c,4);old=[ef.key(m.numpy()) for m in ck['all_phase_masks'][:,c]]
            t=time.perf_counter();sc=v9.scores(net,x,y,ef.options(rank,old));secs=time.perf_counter()-t
            for level,m,rate in demands:
                for profile,fraction in ar.FRACTIONS.items():
                    lim=ar.quota(snap,fraction,a.concurrent_clients,rate,None);valid=ar.feasible_counts(cal,lim);k,status=ar.auto_select(sc,valid,q)
                    r=dict(seed=seed,client=c,level=level,demand_multiplier=m,profile=profile,quota_fraction=fraction,**snap,**lim,q=q,cap=max(valid,default=0),feasible_cardinalities=' '.join(map(str,sorted(valid))),admitted=int(k is not None),pass_dev=0,resource_violation=0,status=status,shared_search_seconds=secs,features=np.nan,dev_f1=np.nan,cpu_used_s_per_s=np.nan,storage_bytes=np.nan,cpu_utilization_of_quota_pct=np.nan,storage_utilization_of_quota_pct=np.nan)
                    if k is not None:
                        cc=compact.cost(net,len(k));cpu=cal.loc[cal.k==len(k),'cpu_s_row'].item()*rate;assert len(k) in valid
                        r.update(features=len(k),mask=ef.serial(k),dev_f1=sc[k],pass_dev=int(sc[k]>=q),cpu_used_s_per_s=cpu,storage_bytes=cc['storage_bytes'],cpu_utilization_of_quota_pct=100*cpu/lim['cpu_s_per_s'],storage_utilization_of_quota_pct=100*cc['storage_bytes']/lim['storage_bytes_limit'],mac_row=cc['mac_row'],input_bytes_row=cc['input_bytes_row'],resource_violation=int(cpu>lim['cpu_s_per_s'] or cc['storage_bytes']>lim['storage_bytes_limit']))
                    rows.append(r)
            print('E4',seed,c,'L3 caps',[(r['profile'],r['cap']) for r in rows[-20:] if r['level']=='L3'],flush=True);pd.DataFrame(rows).to_csv(out/'CLIENT_WORKLOADS.csv',index=False)
    d=pd.DataFrame(rows);pd.DataFrame(snaps).to_csv(out/'MONITOR.csv',index=False);keys=['level','profile'];s=d.groupby(keys).agg(cases=('client','size'),admitted=('admitted','sum'),pass_count=('pass_dev','sum'),violations=('resource_violation','sum'),mean_cap=('cap','mean'),mean_selected_admitted=('features','mean'),mean_dev_f1_admitted=('dev_f1','mean'),mean_cpu_quota_use_pct=('cpu_utilization_of_quota_pct','mean'),mean_ram_proxy_quota_use_pct=('storage_utilization_of_quota_pct','mean'));s['admission_pct']=100*s.admitted/s.cases;s['quality_pass_pct_all']=100*s.pass_count/s.cases;s.to_csv(out/'SUMMARY.csv');(out/'SOURCES.json').write_text(json.dumps(sources,indent=2));print('\n=== E4 AUTO CAP BY MEASURED CAPACITY / WORKLOAD ===\n',s.to_string())
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for field,label in [('mean_cap','Automatically derived feature cap'),('mean_selected_admitted','Selected raw features (admitted cases)'),('admission_pct','Admission rate (%)'),('quality_pass_pct_all','DEV quality success (% of all cases)')]:
        ax=s[field].unstack('profile').plot.bar(figsize=(9,4),rot=0);ax.set_ylabel(label);ax.set_xlabel('Synthetic service-demand level');ax.figure.tight_layout();ax.figure.savefig(out/(field+'.png'),dpi=160);plt.close(ax.figure)

def self_test():
    u={tuple(range(6)):.55,tuple(range(10)):.61,tuple(range(15)):.64};assert quality_choice(u,.60)==(tuple(range(10)),True);assert quality_choice(u,.66)==(tuple(range(15)),False)
    cal=pd.DataFrame([dict(k=k,cpu_s_row=k*1e-5,storage_bytes=k*100,input_bytes_row=k*52) for k in range(6,40)]);snap=dict(cpu_headroom_cores=3.9,available_ram_bytes=10000000);r=anchor(cal,snap,10);assert np.isclose(r,1000);caps=[]
    for f in ar.FRACTIONS.values():caps.append(max(ar.feasible_counts(cal,ar.quota(snap,f,10,r,None)),default=0))
    assert caps==[9,19,29,39],caps;assert not ar.feasible_counts(cal,ar.quota(snap,.25,10,r*2,None));print('PASS: shared quality thresholds, sufficient/fallback, workload-derived admission and infeasibility')

def main(a):
    fl.ARCH='residual';fl.ROBUST=False;out=a.output or a.root/f'Experiment_{a.experiment:02d}/Reports'/('V10_Common_Quality_DEV' if a.experiment==2 else 'V10_Automatic_Workload_Sweep_DEV');out.mkdir(parents=True,exist_ok=False)
    (out/'PROTOCOL.json').write_text(json.dumps(dict(scope=__doc__,experiment=a.experiment,seeds=a.seeds,targets=TARGETS,demand_multipliers=DEMAND,profile_fractions=ar.FRACTIONS,concurrent_clients=a.concurrent_clients,threads=a.threads,repeats=a.repeats,platform=platform.platform(),script_sha=e1.sha(Path(__file__))),indent=2));ds,manifest=ar.load_data(a.root)
    if a.experiment==2:e2(a,ds,out)
    else:e4(a,ds,manifest,out)
    print('OUTPUT:',out,'\nFrozen DEV only. No hardware capacity certification, network traffic measurement or new training.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('DMSFA_Experiments'));p.add_argument('--output',type=Path);p.add_argument('--experiment',type=int,choices=(2,4),default=4);p.add_argument('--seeds',nargs='+',type=int,choices=ar.SEEDS,default=ar.SEEDS);p.add_argument('--concurrent-clients',type=int,default=10);p.add_argument('--threads',type=int,default=4);p.add_argument('--repeats',type=int,default=7);p.add_argument('--self-test',action='store_true');a=p.parse_args();assert a.threads>0 and a.concurrent_clients>0 and a.repeats>=3 and len(a.seeds)==len(set(a.seeds));torch.set_num_threads(a.threads);self_test() if a.self_test else main(a)
