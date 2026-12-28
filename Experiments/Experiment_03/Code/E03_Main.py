#!/usr/bin/env python3
"""Frozen V10 exploratory E3-E6 evaluation. No training; no independent TEST.
E3: bounded candidate sufficiency, not proof of global optimality.
E4: feature-count caps (unit proxy, not physical CPU/RAM/bandwidth).
E5: controlled q sweep, fixed original final cap and model; not training-level ablation.
E6: actual V9 training logs (V10 is a post-training repair) and frozen V10 deployment
phase replay against a static minimum-cap mask. Not a no-shock retraining experiment.
All new candidates locked using FIT rankings and DEV scores before AUDIT evaluation.
"""
import argparse,json,time,tempfile
from pathlib import Path
import numpy as np,pandas as pd,torch
import DMSFA_NewData_MultiBudgetRobust_v3 as fl
import DMSFA_NewData_TightBudget_v9 as v9

SEEDS=[42,123,456,789,2026]
GRID=[6,10,15,20,25,30,39]
QS=[.54,.57,.60,.63,.66]

def key(m):return tuple(np.flatnonzero(m).tolist())
def serial(k):return ' '.join(map(str,k))
def parse(s):return tuple(map(int,str(s).split()))
def options(rank,old_masks):
    # At every cardinality: local FIT MI prefix and prefixes of previous
    # masks ordered by FIT MI then completed with remaining ranked features.
    rank=list(map(int,rank));orders=[rank]
    for m in old_masks:
        s=set(m);orders.append([j for j in rank if j in s]+[j for j in rank if j not in s])
    return sorted({tuple(sorted(o[:k])) for o in orders for k in range(6,fl.D+1)}|set(old_masks))

def choose(scores,q,cap):
    feasible=[k for k in scores if len(k)<=cap];assert feasible
    good=[k for k in feasible if scores[k]>=q]
    return min(good,key=lambda k:(len(k),-scores[k],k)) if good else min(feasible,key=lambda k:(-scores[k],len(k),k))

def exact(scores,k):return min((s for s in scores if len(s)==k),key=lambda s:(-scores[s],s))

def plan(net,xd,yd,rank,old_masks,c,seed):
    start=time.perf_counter(); pool=options(rank,old_masks);s=v9.scores(net,xd,yd,pool);elapsed=time.perf_counter()-start
    q,b=fl.risk_budget(c,4);cap=int(np.floor(b+1e-8));rows=[]
    def add(exp,case,k,target,budget,**extra):
        rows.append(dict(experiment=exp,seed=seed,client=c,case=case,q=target,cap=budget,features=len(k),mask=serial(k),dev_f1=s[k],dev_pass=bool(s[k]>=target and len(k)<=budget),**extra))
    # E3 exact K curve and minimum discovered sufficient cardinality at actual cap.
    for k in GRID:add('E3',f'K{k}',exact(s,k),q,k)
    add('E3','minimum_or_fallback',choose(s,q,cap),q,cap)
    # E4 resource sweep holds final q fixed, allows smaller sufficient masks.
    for k in GRID:add('E4',f'cap{k}',choose(s,q,k),q,k)
    # E5 changes q only, pool and cap fixed.
    for t in QS:add('E5',f'q{t:.2f}',choose(s,t,cap),t,cap)
    # One feasible static mask for all phases; chosen at strictest cap and highest q.
    mincap=min(int(np.floor(fl.risk_budget(c,p)[1]+1e-8)) for p in range(5));maxq=max(fl.risk_budget(c,p)[0] for p in range(5));static=choose(s,maxq,mincap)
    for p,k in enumerate(old_masks):
        t,b=fl.risk_budget(c,p);cap_p=int(np.floor(b+1e-8));add('E6','dynamic',k,t,cap_p,phase=p+1);add('E6','static',static,t,cap_p,phase=p+1)
    return rows,dict(seed=seed,client=c,candidates=len(pool),score_seconds=elapsed,minimum_tested_sufficient=next((k for k in range(6,cap+1) if any(len(t)==k and s[t]>=q for t in s)),None))

def evaluate(rows,net,xa,ya):
    s=v9.scores(net,xa,ya,sorted(set(parse(r['mask']) for r in rows)))
    for r in rows:
        z=s[parse(r['mask'])];r.update(audit_f1=z,audit_pass=bool(z>=r['q'] and r['features']<=r['cap']),accepted=bool(r['dev_pass'] and z>=r['q']),budget_violation=bool(r['features']>r['cap']),dev_deficit=max(0,r['q']-r['dev_f1']),audit_deficit=max(0,r['q']-z))
    return rows

def summarize(d,keys):
    p=d.groupby(['seed',*keys],dropna=False).agg(mean_f1=('audit_f1','mean'),dev_f1=('dev_f1','mean'),features=('features','mean'),passes=('accepted','sum'),violations=('budget_violation','sum'),cases=('client','size'),mean_deficit=('audit_deficit','mean')).reset_index()
    s=p.groupby(keys,dropna=False).agg(seeds=('seed','nunique'),macro_f1=('mean_f1','mean'),sd=('mean_f1','std'),dev_f1=('dev_f1','mean'),features=('features','mean'),passes=('passes','sum'),violations=('violations','sum'),cases=('cases','sum'),audit_deficit=('mean_deficit','mean')).reset_index();return p,s

def main(a):
    fl.ARCH='residual';fl.ROBUST=False;r=a.root/'Experiment_02/Results';rep=r/'V10_FiveSeed_Replication';base=a.root/'Experiment_12/Results/NewData_MultiBudgetRobust_v3/seed42_60r';sample=a.root/'00_IEEE_Targets/Reports/OriginalCSVVolumeGate_v2/seed42/SAMPLED_RECORDS.npz';mh=v9.sha(sample)
    assert v9.sha(fl.__file__)==v9.TRAINER_SHA
    for p in [base/'PROTOCOL.json',rep/'PROTOCOL.json']:assert json.loads(p.read_text())['sample_sha256']==mh
    x,y,p,labels,features,clients,small,_=fl.load(sample,42,2500);assert (p==0).sum()==288055
    with np.load(base/'PARTITIONS.npz',allow_pickle=False) as z:
        for k,v in [('client',clients),('small_fit',small),('part',p)]:assert np.array_equal(z[k],v),k
    with np.load(base/'PREPROCESSING.npz',allow_pickle=False) as z:
        mean,scale,edges=z['mean'],z['scale'],z['edges'];assert np.array_equal(z['labels'].astype(str),labels) and np.array_equal(z['features'].astype(str),features)
    for u,v in zip((mean,scale,edges),fl.prep(x,small)):assert np.allclose(u,v,rtol=1e-10,atol=1e-12)
    e=fl.encode(x,mean,scale,edges);ds=[]
    for c in range(fl.K):
        t=(p==0)&(clients==c);d=(p==1)&(clients==c);s=(p==2)&(clients==c);ds.append((e[d],y[d],e[s],y[s],fl.ranks(x[t],y[t],edges)))
    del e,x,y
    outs={f'E{i}':a.root/f'Experiment_{i:02d}/Reports/V10_Frozen_Phase_Evidence' for i in range(3,7)}
    for o in outs.values():
        if o.exists():raise FileExistsError(o)
    specs=[];sources=[sample,base/'PARTITIONS.npz',base/'PREPROCESSING.npz',Path(__file__),Path(fl.__file__),Path(v9.__file__)]
    for seed in SEEDS:
        v=r/'NewData_FixedCountRepair_v10/seed42_60r' if seed==42 else rep/f'seed{seed}/V10'
        train=a.root/'Experiment_12/Results/NewData_TightBudget_v9/seed42_60r/DMSFA_V9_TightBudget' if seed==42 else rep/f'seed{seed}/V9'
        g=v/'ALL_COMPARISONS.csv';ck=v/'FINAL.pt';rr=train/'CLIENT_ROUNDS.csv'
        if seed!=42:assert json.loads((rep/f'seed{seed}/COMPLETE.json').read_text())['sha']==v9.sha(g)
        for f in [g,ck,rr]:assert f.is_file(),f;sources.append(f)
        specs.append((seed,g,ck,rr))
    manifest=dict(scope=__doc__,seeds=SEEDS,sample_sha256=mh,grid=GRID,risk_targets=QS,files={str(f):v9.sha(f) for f in sources})
    for o in outs.values():o.mkdir(parents=True);(o/'PROTOCOL.json').write_text(json.dumps(manifest,indent=2))
    locked=[];counts=[];logs=[];models={};references={}
    for seed,g,ck,rr in specs:
        t=pd.read_csv(g);t=t[t.method=='DMSFA_V10_repair'].sort_values(['phase','client']);assert list(zip(t.phase,t.client))==[(p+1,c) for p in range(5) for c in range(fl.K)]
        cp=torch.load(ck,map_location='cpu',weights_only=True);models[seed]=cp;references[seed]=t
        z=pd.read_csv(rr).sort_values(['round','client']);assert list(zip(z['round'],z.client))==[(p+1,c) for p in range(60) for c in range(fl.K)];z['seed']=seed;logs.append(z)
        for c,(xd,yd,xa,ya,rank) in enumerate(ds):
            net=fl.model({**cp['shared'],**cp['heads'][c]});old=[key(m.numpy()) for m in cp['all_phase_masks'][:,c]];g0=t[t.client==c];assert old==[parse(i) for i in g0['mask']]
            rows,co=plan(net,xd,yd,rank,old,c,seed);dr=[z for z in rows if z['experiment']=='E6' and z['case']=='dynamic'];assert np.allclose([z['dev_f1'] for z in dr],g0.dev_f1,atol=1e-8,rtol=0)
            locked+=rows;counts.append(co);print('locked',seed,c,'candidates',co['candidates'],flush=True)
    table=pd.DataFrame(locked);assert table.dev_pass.notna().all()
    for exp,o in outs.items():table[table.experiment==exp].to_csv(o/'LOCKED_DEV.csv',index=False)
    print('ALL NEW MASKS LOCKED; AUDIT follows',flush=True)
    for (seed,c),d in table.groupby(['seed','client']):
        cp=models[seed];net=fl.model({**cp['shared'],**cp['heads'][c]});xa,ya=ds[c][2:4];ev=evaluate(d.to_dict('records'),net,xa,ya);sub=pd.DataFrame(ev);dr=sub[(sub.experiment=='E6')&(sub.case=='dynamic')];ref=references[seed];ref=ref[ref.client==c];assert np.allclose(dr.audit_f1,ref.audit_f1,atol=1e-8,rtol=0);assert np.array_equal(dr.accepted,ref.accepted);table.loc[d.index,sub.columns]=sub.to_numpy()
    # Newly assigned boolean columns may be object dtype; normalize explicitly.
    for col in ['accepted','budget_violation','audit_pass']:table[col]=table[col].astype(bool)
    assert not table.budget_violation.any()
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for exp,o in outs.items():
        d=table[table.experiment==exp].copy();ks=['case','phase'] if exp=='E6' else ['case'];per,s=summarize(d,ks);d.to_csv(o/'CLIENT_METRICS.csv',index=False);per.to_csv(o/'PER_SEED.csv',index=False);s.to_csv(o/'SUMMARY.csv',index=False)
        fig,ax=plt.subplots(figsize=(9,4.5))
        if exp=='E6':
            for name,g in s.groupby('case'):ax.plot(g.phase,g.macro_f1,marker='o',label=name)
            ax.set_xlabel('Deployment phase');ax.legend()
        else:
            z=s.copy();z['sort']=z.case.str.extract(r'(\d+(?:\.\d+)?)')[0].astype(float);z=z.sort_values('sort',na_position='last');ax.bar(z.case,z.macro_f1,yerr=z.sd,capsize=3);ax.tick_params(axis='x',rotation=25)
        ax.set_ylim(0,1);ax.set_ylabel('Mean client Macro-F1 (AUDIT)');fig.tight_layout();fig.savefig(o/'MACRO_F1.png',dpi=160);plt.close(fig)
        print('\n===',exp,'===');print(s.to_string(index=False));print('OUTPUT:',o,flush=True)
    pd.DataFrame(counts).to_csv(outs['E3']/'SEARCH_ACCOUNTING.csv',index=False)
    lg=pd.concat(logs,ignore_index=True);lg['phase']=(lg['round']-1)%5+1;lg['budget_violation']=lg.features>lg.budget+1e-8;lg['deployed_dev_quality_met']=lg.deployed_dev_f1>=lg.q
    lg.to_csv(outs['E6']/'V9_TRAINING_ROUND_LOGS.csv',index=False);curve=lg.groupby(['seed','round']).agg(dev_f1=('deployed_dev_f1','mean'),features=('features','mean'),passes=('deployed_dev_quality_met','sum'),violations=('budget_violation','sum')).reset_index();curve.to_csv(outs['E6']/'V9_TRAINING_CURVES.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,4.5));ax.plot(curve.groupby('round').dev_f1.mean());ax.set_xlabel('Actual V9 training round (before V10 repair)');ax.set_ylabel('Mean client DEV Macro-F1');fig.tight_layout();fig.savefig(outs['E6']/'V9_TRAINING_CURVE.png',dpi=160);plt.close(fig)
    print('Completed E3-E6 frozen exploratory evidence; no global minimum proof, independent TEST, physical certificate or controlled no-shock retraining.')

def self_test():
    fl.ARCH='residual';fl.ROBUST=False;torch.manual_seed(1);net=fl.Net();x=torch.randn(68,fl.D*fl.N);y=np.tile(np.arange(fl.C),2);rank=np.arange(fl.D);old=[tuple(range(int(fl.risk_budget(0,i)[1]))) for i in range(5)];rows,co=plan(net,x[:34],y[:34],rank,old,0,42);d=pd.DataFrame(evaluate(rows,net,x[34:],y[34:]));assert len(d)==30 and not d.budget_violation.any();assert len(d[d.experiment=='E6'])==10;assert d[(d.experiment=='E6')&(d.case=='static')]['mask'].nunique()==1;assert choose({(0,):.8,(0,1):.9},.7,2)==(0,);assert choose({(0,):.8,(0,1):.9},.95,2)==(0,1);p,s=summarize(d[d.experiment=='E6'],['case','phase']);assert len(s)==10;print('PASS: frozen candidate grid, minimum/fallback, fixed-cap risk sweep, static feasibility, phase replay and summaries')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('DMSFA_Experiments'));p.add_argument('--threads',type=int,default=4);p.add_argument('--self-test',action='store_true');a=p.parse_args();torch.set_num_threads(a.threads)
    if a.self_test:self_test()
    else:main(a)
