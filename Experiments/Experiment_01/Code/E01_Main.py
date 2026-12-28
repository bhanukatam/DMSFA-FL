#!/usr/bin/env python3
'''One-shot held-out Gotham binary evaluation, fixed natural-prevalence 2% packet
sample, five predeclared training seeds, all arms and three fixed phase-5 profiles.
No training, recalibration, mask changes, best-head selection or TEST feedback.
Test label inventory was inspected before training. Group-disjoint, not campaign-independent.
'''
import argparse, hashlib, json, tempfile, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
import DMSFA_Gotham_Frozen_DEV_Benchmark as b
import DMSFA_Gotham_FrozenSplit_Prepare as prep

MIXED=('iotsim-ip-camera-museum','iotsim-ip-camera-street')
BENIGN=('iotsim-combined-cycle-tls','iotsim-predictive-maintenance','iotsim-stream-consumer')
SEEDS=b.SEEDS
FRACTION=.02
SAMPLE_SEED=20261119

def require(ok,msg):
    if not ok: raise ValueError(msg)

def verify_manifest(path,name):
    m=json.loads((path/name).read_text())
    for n,h in m.items():require(b.sha(path/n)==h,f'Manifest mismatch: {path/n}')
    return m

def load_frozen(root,pp,seeds,synthetic=False):
    models={};meta=None
    for seed in seeds:
        p=root/f'seed{seed}';complete=json.loads((p/'COMPLETE.json').read_text());pr=json.loads((p/'PROTOCOL.json').read_text())
        require(complete['seed']==seed and pr['seed']==seed and complete['test_files_opened']==pr['test_files_opened']==0,'Unexpected seed or test accessed')
        require(b.sha(p/'FROZEN_MANIFEST.json')==complete['freeze_manifest_sha256'] and b.sha(p/'SUMMARY.csv')==complete['summary_sha256'],'Complete marker mismatch')
        mf=verify_manifest(p,'FROZEN_MANIFEST.json');require(set(mf)=={'PROTOCOL.json','INITIAL.pt','PREPROCESSING.npz','ALL_LOCAL_GATES.csv'}|{f'{a}/FROZEN.pt' for a in b.ARMS},'Unexpected frozen manifest entries')
        require(pr['prep_manifest_sha256']==b.sha(pp/'MANIFEST.json'),'Preparation mismatch')
        require(pr['runner_sha256']==b.sha(b.__file__),'Benchmark runner changed since freeze')
        require(pr['source_hashes']=={Path(m.__file__).name:b.sha(m.__file__) for m in (b.fl,b.v9,b.v10,b.v7,b.fed)},'Training module source changed')
        if not synthetic:require((pr['rounds'],pr['epochs'],pr['batch'])==(60,3,512),'Unexpected training protocol')
        with np.load(p/'PREPROCESSING.npz',allow_pickle=False) as z:
            features=z['features'].tolist();m,sc,e=z['mean'].copy(),z['scale'].copy(),z['edges'].copy();require(float(z['missing_sentinel'])==-1.,'Missing sentinel mismatch')
        require(features==pr['features'] and len(features)==12 and np.isfinite(m).all() and (sc>0).all() and np.isfinite(e).all(),'Preprocessor mismatch')
        if meta is None:
            meta=(features,m,sc,e,pr['all_phase_q_caps']);b.setup(len(features))
        else:require(features==meta[0] and all(np.array_equal(a,z) for a,z in zip((m,sc,e),meta[1:4])) and pr['all_phase_q_caps']==meta[4],'Seeds differ in preprocessing or caps')
        gates=pd.read_csv(p/'ALL_LOCAL_GATES.csv')
        for arm in b.ARMS:
            ck=torch.load(p/arm/'FROZEN.pt',map_location='cpu',weights_only=True);require(ck['arm']==arm and ck['round']==pr['rounds'],'Checkpoint mismatch')
            masks=ck['masks'].numpy();require(masks.shape==(5,3,12) and np.isin(masks,[0,1]).all(),'Invalid masks')
            require(len(ck['heads'])==(3 if arm==b.ARMS[-1] else 0),'Invalid heads')
            for c in range(3):
                mask=masks[4,c];q,cap=meta[4][4][c];g=gates[(gates.arm==arm)&(gates.phase==5)&(gates.client==c)];require(len(g)==1 and int(g.iloc[0].features)==mask.sum() and int(g.iloc[0].cap)==cap and abs(g.iloc[0].q-q)<1e-9,'Gate mismatch')
                require(set(map(int,str(g.iloc[0]['mask']).split()))==set(np.flatnonzero(mask)),'Gate mask mismatch')
                if arm in b.ARMS[2:]: require(mask.sum()<=cap,'Constrained checkpoint violates cap')
                models[seed,arm,c]=(b.fl.model(b.state_for(ck,c)).eval(),b.fl.expanded(mask),int(mask.sum()),float(q),int(cap))
    return models,meta

@torch.inference_mode()
def run(raw_root,pp,bench,out,seeds=SEEDS,fraction=FRACTION,synthetic=False,chunksize=100000):
    require(not out.exists(),f'Output already exists: {out}; preserve the original test results')
    verify_manifest(pp,'MANIFEST.json');p=json.loads((pp/'PROTOCOL.json').read_text());plan=pd.read_csv(pp/'CAPTURE_SPLIT.csv');held=plan[plan.partition=='HELD_OUT_TEST'];names=sorted(held.file.unique())
    require(set(held.group)==set(MIXED+BENIGN) and names==sorted(p['held_out_files']),'Unexpected test split')
    require(not set(held.group)&set(p['groups']['FIT_LOCAL_SELECT']+p['groups']['EXTERNAL_DEV']),'Group overlap')
    models,meta=load_frozen(bench,pp,seeds,synthetic);features,mean,scale,edges,_=meta
    hashes=set()
    for split in ('FIT','LOCAL_SELECT','EXTERNAL_DEV'):
        hashes.update(int(h,16) for h in pd.read_csv(pp/f'{split}.csv',usecols=['packet_hash'],dtype=str).packet_hash)
    hashes=np.array(sorted(hashes),dtype=np.uint64)
    out.mkdir(parents=True);b.dump(out/'TEST_PROTOCOL.json',dict(scope=__doc__,seeds=list(seeds),sample_fraction=fraction,sample_seed=SAMPLE_SEED,sampling='independent Bernoulli sample of rows before label filtering, same sample for all arms and seeds',phase=5,mixed_groups=MIXED,benign_groups=BENIGN,unknown='exclude from binary calculation; inventory and sampled counts reported',overlap='exclude sampled projected packet identities shared with prepared FIT/LOCAL_SELECT/EXTERNAL_DEV; report exclusions; no dedup within test so packet frequency preserved',features=features,prep_manifest_sha256=b.sha(pp/'MANIFEST.json'),frozen_manifest_sha256={str(s):b.sha(bench/f'seed{s}'/'FROZEN_MANIFEST.json') for s in seeds},script_sha256=b.sha(__file__),test_files=names))
    accum={};audit=[];lc=[];t=time.perf_counter();counts_by_group={}
    for name in names:
        group=prep.group_of(name);expected=held[held.file==name].set_index('label').rows.astype(int).to_dict();counts={};sampled={};retained={};overlap=0;seed=int.from_bytes(hashlib.sha256(f'{SAMPLE_SEED}/{name}'.encode()).digest()[:8],'little');rng=np.random.default_rng(seed)
        for d in pd.read_csv(raw_root/name,usecols=p['raw_columns'],dtype=str,chunksize=chunksize):
            take=rng.random(len(d))<fraction
            yall=d.label.fillna('MISSING').str.strip()
            for l,n in yall.value_counts().items():counts[l]=counts.get(l,0)+int(n)
            d=d.loc[take].copy();labels=yall.loc[take].to_numpy(str)
            for l,n in pd.Series(labels,dtype=str).value_counts().items():sampled[l]=sampled.get(l,0)+int(n)
            valid=labels!='Unknown';d=d.iloc[np.flatnonzero(valid)];labels=labels[valid]
            if not len(d):continue
            h=pd.util.hash_pandas_object(d[['frame.time',*p['features']]].fillna('<MISSING>'),index=False).to_numpy(np.uint64)
            keep=~np.isin(h,hashes,kind='sort');overlap+=int((~keep).sum());d=d.iloc[np.flatnonzero(keep)];labels=labels[keep]
            if not len(d):continue
            for l,n in pd.Series(labels).value_counts().items():retained[l]=retained.get(l,0)+int(n)
            y=(labels!='Benign').astype(np.int64)
            x=pd.DataFrame({f:prep.numeric(d[f],f) for f in features});raw_x=x[features].to_numpy(dtype=np.float64,copy=True);raw_x[~np.isfinite(raw_x)]=-1.;enc=b.fl.encode(raw_x,mean,scale,edges)
            # Each fixed profile predicts every eligible sampled packet. No test adaptation.
            distinct=np.unique(labels);idx=[labels==l for l in distinct]
            for key,(net,mask,*_) in models.items():
                pred=torch.cat([net(z*mask).argmax(1) for z in enc.split(4096)]).numpy();k=(*key,group);a=b.cm(y,pred);accum[k]=accum.get(k,np.zeros((2,2),np.int64))+a
                for lab,where in zip(distinct,idx):
                    k2=(*key,group,str(lab));n=int(where.sum());success=int((pred[where]==y[where]).sum());prev=counts_by_group.get(k2,(0,0));counts_by_group[k2]=(prev[0]+n,prev[1]+success)
        require(counts==expected,f'Raw inventory mismatch: {name}')
        for l,n in counts.items():lc.append(dict(file=name,group=group,label=l,population=n,sampled=sampled.get(l,0),retained=retained.get(l,0)))
        audit.append(dict(file=name,group=group,rows=sum(counts.values()),sampled=sum(sampled.values()),unknown_sampled=sampled.get('Unknown',0),development_overlap_removed=overlap,retained=sum(retained.values())))
        print(f'{name}: {sum(counts.values()):,} rows, {sum(retained.values()):,} eligible sampled, overlap removed={overlap}',flush=True)
    rows=[];pools=[];attack=[]
    for (seed,arm,c),(_,_,k,q,cap) in models.items():
        for g in MIXED+BENIGN:
            a=accum.get((seed,arm,c,g),np.zeros((2,2),np.int64));v=b.metrics(a);require(v['n']>0,f'Empty group {g}')
            if g in MIXED:require(v['macro_f1'] is not None,f'Missing binary class within {g}')
            else:require(v['fn']+v['tp']==0,f'Unexpected attacks in {g}')
            rows.append(dict(seed=seed,arm=arm,profile=c,group=g,features=k,q=q,cap=cap,**v))
        for scope,groups in [('mixed',MIXED),('benign_only',BENIGN),('all',MIXED+BENIGN)]:
            a=sum((accum[seed,arm,c,g] for g in groups),np.zeros((2,2),np.int64));v=b.metrics(a);pools.append(dict(seed=seed,arm=arm,profile=c,scope=scope,features=k,q=q,cap=cap,budget_met=k<=cap,quality_met=v['macro_f1'] is not None and v['macro_f1']>=q,**v))
    for (seed,arm,c,g,l),(n,correct) in sorted(counts_by_group.items()):attack.append(dict(seed=seed,arm=arm,profile=c,group=g,label=l,n=n,correct=correct,correct_rate=correct/n))
    d=pd.DataFrame(pools);summ=[]
    for (s,a),z in d.groupby(['seed','arm']):
        m=z[z.scope=='mixed'];bn=z[z.scope=='benign_only'];all_=z[z.scope=='all'];summ.append(dict(seed=s,arm=a,mixed_macro_f1=m.macro_f1.mean(),worst_profile_f1=m.macro_f1.min(),mixed_attack_recall=m.attack_recall.mean(),mixed_fpr=m.fpr.mean(),benign_only_fpr=bn.fpr.mean(),all_groups_macro_f1=all_.macro_f1.mean(),all_groups_fpr=all_.fpr.mean(),features=m.features.mean(),mixed_joint_passes=int((m.quality_met&m.budget_met).sum()),all_group_joint_passes=int((all_.quality_met&all_.budget_met).sum())))
    summary=pd.DataFrame(summ);means=summary.groupby('arm').mean(numeric_only=True).drop(columns='seed');wide=summary.pivot(index='seed',columns='arm',values='mixed_macro_f1');ref=wide[b.ARMS[-1]];gains=[]
    from scipy.stats import t as student
    for arm in b.ARMS[:-1]:
        delta=ref-wide[arm];n=len(delta);ci=float(student.ppf(.975,n-1)*delta.std(ddof=1)/np.sqrt(n)) if n>1 else float('nan');base=wide[arm].mean();gains.append(dict(baseline=arm,seeds=n,mean_difference=delta.mean(),ci_low=delta.mean()-ci,ci_high=delta.mean()+ci,relative_gain_pct=100*(ref.mean()/base-1) if base>0 else None,positive_seeds=int((delta>0).sum()),max_possible_relative_gain_pct=100*(1/base-1) if base>0 else None))
    for name,frame in [('FILE_AUDIT',pd.DataFrame(audit)),('LABEL_COUNTS',pd.DataFrame(lc)),('GROUP_METRICS',pd.DataFrame(rows)),('PROFILE_POOLS',d),('LABEL_RECALL',pd.DataFrame(attack)),('PER_SEED',summary),('SUMMARY',means.reset_index()),('PAIRED',pd.DataFrame(gains))]:frame.to_csv(out/f'{name}.csv',index=False)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for col in ['mixed_macro_f1','all_groups_macro_f1','benign_only_fpr','features']:
        fig,ax=plt.subplots(figsize=(8,4));v=means.loc[list(b.ARMS),col];ax.bar(['FedAvg','Fed-FeRe','Capped\nFed-FeRe','DMSFA'],v);ax.set_ylabel(col.replace('_',' '));ax.set_title('Gotham held-out devices · frozen test sample');ax.set_ylim(0,12.5 if col=='features' else 1.0);fig.tight_layout();fig.savefig(out/f'{col}.png',dpi=160);plt.close(fig)
    b.dump(out/'COMPLETE.json',dict(test_files=len(names),sampled_rows=int(pd.DataFrame(audit).sampled.sum()),eligible_rows=int(pd.DataFrame(audit).retained.sum()),seconds=time.perf_counter()-t,manifest={f.name:b.sha(f) for f in out.iterdir() if f.is_file()}))
    print('\n=== HELD-OUT TEST SUMMARY ===\n'+means.to_string()+'\n\nPAIRED\n'+pd.DataFrame(gains).to_string(index=False));print('OUTPUT:',out,'\nNo model updated. Do not tune on this test.');return summary

def selftest():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)/'raw';root.mkdir();records=[]
        for j,(part,gs) in enumerate(prep.GROUPS.items()):
            for k,g in enumerate(gs):
                n=300;f=g+'-1.csv';d=pd.DataFrame({col:np.arange(n).astype(str) for col in prep.FEATURES});d['ip.tos']=np.nan;d['ip.flags']='0x02';d['frame.time']=[f'{j}-{k}-{i}' for i in range(n)];d['label']=np.tile(['Benign','TCP Scan','Unknown'],n//3) if g not in BENIGN else 'Benign';d.to_csv(root/f,index=False)
                for l,c in d.label.value_counts().items():records.append(dict(file=f,group=g,label=l,rows=c))
        inv=Path(tmp)/'inventory.csv';pd.DataFrame(records).to_csv(inv,index=False);pp=Path(tmp)/'prep';prep.run(root,inv,pp,42,63);ds,ranks,chi,ex,m=b.prepare(pp);bench=Path(tmp)/'bench';b.run(ds,ranks,chi,ex,m,SimpleNamespace(seed=42,rounds=2,epochs=1,batch=64),bench/'seed42');out=Path(tmp)/'test';s=run(root,pp,bench,out,[42],1.,True,57);assert len(s)==4 and s.features.between(6,12).all();a=pd.read_csv(out/'FILE_AUDIT.csv');assert len(a)==5 and a.sampled.sum()==1500;g=pd.read_csv(out/'GROUP_METRICS.csv');assert len(g)==60 and g.groupby('group').n.nunique().eq(1).all();assert pd.read_csv(out/'PROFILE_POOLS.csv').query("scope == 'benign_only'").macro_f1.isna().all()
    print('PASS: frozen manifest, identical sampling across arms, group isolation, unknown exclusion, natural-prevalence confusion counts, benign-only FPR, no training in test evaluator')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prep',type=Path,default=b.ROOT/'Gotham_FrozenSplit_PREP');p.add_argument('--benchmark',type=Path,default=b.ROOT/'Gotham_Frozen_DEV_Benchmark');p.add_argument('--root',type=Path,default=Path.home()/'Downloads/GothamDataset2025 2/processed');p.add_argument('--output',type=Path,default=b.ROOT/'Gotham_Frozen_TEST');p.add_argument('--threads',type=int,default=4);p.add_argument('--self-test',action='store_true');a=p.parse_args();torch.set_num_threads(a.threads)
    if a.self_test:selftest()
    else:run(a.root,a.prep,a.benchmark,a.output)
