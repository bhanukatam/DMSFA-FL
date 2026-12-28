"""E2 fixed-budget feature-selection baselines (TRAIN-only selection).

FFS and BFE are explicitly BOUNDED wrapper approximations, NOT exhaustive search.
GA uses fixed-cardinality chromosome crossover and mutation. All masks are
trained and scored with the same MLP + locally balanced loss, and identical
fixed selector-TRAIN / selector-VALIDATION subsets drawn from client TRAIN.
The global reporting validation and held-out test set are NEVER selector inputs.
"""
from __future__ import annotations
import copy
import time
from dataclasses import dataclass
import numpy as np
from sklearn.metrics import f1_score
from dmsfa_core import train_subset,evaluate,make_mask,seed_all


def safe_selector_subsets(clients,seed,ntrain=1200,nvalid=400):
    """Two disjoint subsets of CLIENT TRAIN only; class-conscious sampling.

    To avoid feature selection ignoring rare classes, allocate up to a few
    sampled examples for each class before distributing remainder uniformly.
    No local or global validation records are accessed.
    """
    if ntrain<50 or nvalid<30:
        raise ValueError('Select at least 50 wrapper-TRAIN and 30 wrapper-VALIDATION rows')
    X=np.concatenate([c['X_train'] for c in clients],axis=0)
    y=np.concatenate([c['y_train'] for c in clients],axis=0)
    rng=np.random.default_rng(seed+8291)
    n=min(len(y),ntrain+nvalid)
    if n<100: raise ValueError('Too few client-TRAIN rows for wrapper evaluation')
    classes=np.unique(y)
    chosen=[]
    per_class=max(1,min(6,n//(4*len(classes))))
    for cls in classes:
        ix=np.flatnonzero(y==cls)
        chosen.extend(rng.choice(ix,size=min(len(ix),per_class),replace=False).tolist())
    chosen=np.unique(np.array(chosen,dtype=int))
    if len(chosen)>n: chosen=rng.choice(chosen,size=n,replace=False)
    if len(chosen)<n:
        rest=np.setdiff1d(np.arange(len(y)),chosen,assume_unique=True)
        additional=rng.choice(rest,size=n-len(chosen),replace=False)
        chosen=np.concatenate([chosen,additional])
    rng.shuffle(chosen)
    v=min(nvalid,max(30,int(n*.25)))
    if n-v<50:raise ValueError('Insufficient wrapper-TRAIN after split')
    tr,va=chosen[v:],chosen[:v]
    if len(set(tr.tolist())&set(va.tolist())):raise AssertionError('Selection split leaked')
    return {'X_train':X[tr], 'y_train':y[tr], 'X_val':X[va], 'y_val':y[va],
        'rows_train':len(tr),'rows_valid':len(va),'classes_train':len(np.unique(y[tr])),
        'classes_valid':len(np.unique(y[va]))}


class MLPSubsetOracle:
    def __init__(self, data, initial_state,nclasses,device,epochs,batch_size,lr,loss,seed,max_evaluations,label='wrapper'):
        self.data=data;self.state=initial_state;self.nclasses=nclasses;self.device=device
        self.epochs=epochs;self.bs=batch_size;self.lr=lr;self.loss=loss;self.seed=seed
        self.max_evaluations=max_evaluations;self.count=0;self.seconds=0.;self.cache={}
        self.label=label
    def score(self, indices):
        key=tuple(sorted(int(i) for i in indices))
        if key in self.cache:return self.cache[key]
        if self.count>=self.max_evaluations:return None
        mask=make_mask(self.data['X_train'].shape[1],key)
        # Same initialization and training order for all candidate subsets.
        state,secs=train_subset(self.state,self.data['X_train'],self.data['y_train'],mask,
            self.nclasses,self.device,self.epochs,self.bs,self.lr,self.loss,self.seed)
        f1=evaluate(state,self.data['X_val'],self.data['y_val'],mask,self.nclasses,self.device)['macro_f1']
        self.count+=1;self.seconds+=secs;self.cache[key]=f1
        if self.count%10==0 or self.count==self.max_evaluations:
            print(f'  {self.label} wrapper candidate {self.count}/{self.max_evaluations} evaluated',flush=True)
        return f1


def select_ffs(oracle,mi_order,k,width):
    # Budgeted forward selection; 0-feature start and MI candidate shortlist.
    selected=[]
    for step in range(k):
        available=[int(j) for j in mi_order if j not in selected]
        proposals=[]
        for j in available[:width]:
            f=oracle.score(selected+[j])
            if f is not None:proposals.append((f,j))
        if proposals:
            proposals.sort(key=lambda x:(-x[0],x[1]));j=proposals[0][1]
        else:j=available[0]
        selected.append(j)
    return selected


def select_bfe(oracle,mi_order,k,width):
    # Budgeted backward elimination; MI-low priority shortlist.
    selected=set(int(j) for j in mi_order)
    reverse=list(reversed([int(j) for j in mi_order]))
    while len(selected)>k:
        available=[j for j in reverse if j in selected]
        proposals=[]
        for j in available[:width]:
            f=oracle.score(selected-{j})
            if f is not None:proposals.append((f,j))
        if proposals:
            proposals.sort(key=lambda x:(-x[0],x[1]));j=proposals[0][1]
        else:j=available[0]
        selected.remove(j)
    return sorted(selected)


def fixed_cardinality_mutation(bits, rng,prob=.35):
    bits=bits.copy()
    if rng.random()<prob:
        on=np.flatnonzero(bits);off=np.flatnonzero(~bits)
        if len(on) and len(off):
            bits[rng.choice(on)]=False;bits[rng.choice(off)]=True
    return bits


def fixed_cardinality_crossover(a,b,k,rng):
    # Union contains both parents; choose common genes preferentially, then mix.
    d=len(a);common=np.flatnonzero(a&b);union=np.flatnonzero(a|b)
    genes=list(common)
    remaining=[int(i) for i in union if i not in genes]
    rng.shuffle(remaining)
    genes+=remaining[:max(0,k-len(genes))]
    if len(genes)<k:
        missing=[i for i in range(d) if i not in genes]
        rng.shuffle(missing);genes+=missing[:k-len(genes)]
    mask=np.zeros(d,dtype=bool);mask[genes[:k]]=True
    return mask


def select_ga(oracle,mi_order,k,popsize,generations,seed):
    d=len(mi_order);rng=np.random.default_rng(seed+911)
    top=np.zeros(d,bool);top[mi_order[:k]]=True
    pop=[top]
    for _ in range(popsize-1):
        m=np.zeros(d,bool);m[rng.choice(d,size=k,replace=False)]=True;pop.append(m)
    scored=[]
    for gen in range(generations):
        all_scored=[]
        for m in pop:
            f=oracle.score(np.flatnonzero(m))
            if f is not None:all_scored.append((f,m.copy()))
        if not all_scored: break
        scored+=all_scored
        all_scored.sort(key=lambda x:-x[0]);parents=[p[1] for p in all_scored[:min(3,len(all_scored))]]
        pop=[p.copy() for p in parents]
        while len(pop)<popsize:
            a,b=rng.choice(len(parents),size=2,replace=True)
            pop.append(fixed_cardinality_mutation(
                fixed_cardinality_crossover(parents[a],parents[b],k,rng),rng))
    if scored:
        scored.sort(key=lambda p:-p[0]);return np.flatnonzero(scored[0][1]).tolist()
    return mi_order[:k].tolist()


def run_e2_selection(clients,global_rank,initial_state,n_classes,device,args):
    """Three train-only wrapper baselines; identical score/training budgets."""
    if args.wrapper_evals<args.baseline_features:
        raise ValueError('wrapper-evals must be >= baseline-features for FFS')
    data=safe_selector_subsets(clients,args.seed,args.wrapper_train_rows,args.wrapper_valid_rows)
    output={};metrics={}
    methods=('FFS','BFE','GA')
    for index,method in enumerate(methods):
        print(f'\nE2 selecting {method} (bounded subset retraining)',flush=True)
        t0=time.perf_counter();cpu0=time.process_time()
        oracle=MLPSubsetOracle(data,initial_state,n_classes,device,
            args.wrapper_epochs,args.batch_size,args.learning_rate,args.loss,
            args.seed*500+23,args.wrapper_evals,label=method)
        if method=='FFS':
            idx=select_ffs(oracle,global_rank,args.baseline_features,args.wrapper_width)
        elif method=='BFE':
            idx=select_bfe(oracle,global_rank,args.baseline_features,args.wrapper_width)
        else:
            idx=select_ga(oracle,global_rank,args.baseline_features,args.ga_population,
                args.ga_generations,args.seed)
        mask=make_mask(len(global_rank),idx)
        output[method]=mask
        print(f'  {method} selected {int(mask.sum())} features with {oracle.count} wrapper trainings',flush=True)
        metrics[method]={
          'algorithm':{'FFS':'bounded-MI-shortlist-forward','BFE':'bounded-MI-shortlist-backward',
               'GA':'fixed-K-genetic-search'}[method],
          'feature_indices':np.flatnonzero(mask).tolist(),
          'feature_count':int(mask.sum()),
          'wrapper_evaluations':oracle.count,'wrapper_max_evaluations':oracle.max_evaluations,
          'wrapper_training_seconds':oracle.seconds,
          'selection_wall_seconds':time.perf_counter()-t0,
          'selection_process_cpu_seconds':time.process_time()-cpu0,
          'selector_train_rows':data['rows_train'],
          'selector_valid_rows':data['rows_valid'],
          'selector_train_classes':data['classes_train'],
          'selector_valid_classes':data['classes_valid'],
          'selection_uses_final_global_report_validation':False,
          'selection_is_exhaustive':False,
          'method_limitations': 'Bounded candidate search: not an exhaustive wrapper optimum.'}
    return output,metrics


def measure_inference_latency(state,X,mask,classes,device,limit=1024,repeats=3):
    """Batched prediction latency, excluding model construction/metrics; sync MPS."""
    import torch
    from dmsfa_core import IDSMLP,masked
    n=min(len(X),limit)
    if n==0:return {'ms_per_sample':None,'samples':0}
    model=IDSMLP(X.shape[1],classes).to(device);model.load_state_dict(state);model.eval()
    data=torch.from_numpy(masked(X[:n],mask)).to(device)
    with torch.no_grad():
        for _ in range(2):
            for j in range(0,n,256): _=model(data[j:j+256])
        if device.type=='mps':torch.mps.synchronize()
        times=[]
        for _ in range(repeats):
            start=time.perf_counter()
            for j in range(0,n,256): _=model(data[j:j+256])
            if device.type=='mps':torch.mps.synchronize()
            times.append(time.perf_counter()-start)
    return {'ms_per_sample':float(np.median(times)*1000/n),'samples':n}
