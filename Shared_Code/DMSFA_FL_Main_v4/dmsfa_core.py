"""Consolidated DMSFA-FL research core (PDF 2, Eq 18/32-35/38-41).

Training/validation-only; final test is deliberately not loaded here.
Resources and risk are simulated, not hardware measurements.
"""
from __future__ import annotations
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.backends.mps.is_available(): torch.mps.manual_seed(seed)


class IDSMLP(nn.Module):
    """Manuscript initial MLP configuration D -> 64 -> 32 -> number of classes."""
    def __init__(self, d, n_classes):
        super().__init__()
        self.fc1=nn.Linear(d,64)
        self.fc2=nn.Linear(64,32)
        self.fc3=nn.Linear(32,n_classes)
    def forward(self,x):
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))


def read_data(data_dir,seed,label='Label',val_fraction=0.2,limit_clients=None):
    """Read only TRAIN, validation, clients. Verify global TRAIN rows match clients.

    For quick smoke tests with limit_clients, still verify all ten source client CSVs,
    then use only a subset for local training. Scaler uses selected client TRAIN rows
    only; not local validation nor global reporting validation.
    """
    data_dir=Path(data_dir)
    path_train=data_dir/'splits/train.csv'
    path_val=data_dir/'splits/validation.csv'
    if not path_train.is_file() or not path_val.is_file():
        raise FileNotFoundError(f'Missing required TRAIN/validation split under {data_dir}')
    global_train=pd.read_csv(path_train); global_valid=pd.read_csv(path_val)
    features=[x for x in global_train.columns if x!=label]
    if not features or label not in global_train: raise ValueError('Invalid dataset schema')
    if global_valid.columns.tolist()!=global_train.columns.tolist():
        raise ValueError('TRAIN and global validation schema differ')
    client_paths=sorted((data_dir/'clients').glob('client_*.csv'))
    if not client_paths: raise FileNotFoundError('No client CSV files')
    frames=[]
    for path in client_paths:
        frame=pd.read_csv(path)
        if frame.columns.tolist()!=global_train.columns.tolist():
            raise ValueError(f'Client schema differs: {path.name}')
        frames.append(frame)
    frames_all=pd.concat(frames,ignore_index=True)
    for name,frame in [('TRAIN',global_train),('global validation',global_valid),('combined client partitions',frames_all)]:
        if frame.isna().any().any(): raise ValueError(f'{name} contains missing values')
        if any(not pd.api.types.is_numeric_dtype(frame[x]) for x in features):
            raise ValueError(f'{name}: features must be numeric')
        if not np.isfinite(frame[features].to_numpy(dtype=np.float64)).all():
            raise ValueError(f'{name} has non-finite feature values')
        frame[label]=frame[label].astype(str).str.strip()
    trainhash=np.sort(pd.util.hash_pandas_object(global_train,index=False).to_numpy())
    clienthash=np.sort(pd.util.hash_pandas_object(frames_all,index=False).to_numpy())
    if len(global_train)!=len(frames_all) or not np.array_equal(trainhash,clienthash):
        raise ValueError('Client partitions do not match global TRAIN row-multiset')
    del frames_all,trainhash,clienthash
    le=LabelEncoder().fit(global_train[label]); unseen=set(global_valid[label])-set(le.classes_)
    if unseen: raise ValueError(f'Global validation labels absent from TRAIN: {sorted(unseen)}')
    if limit_clients is not None:
        if limit_clients<1 or limit_clients>len(frames): raise ValueError('Invalid limit_clients')
        frames=frames[:limit_clients]
    Xtrain=[]
    rng=np.random.default_rng(seed)
    split=[]
    for cid,frame in enumerate(frames):
        idx=np.arange(len(frame));rng.shuffle(idx)
        cutoff=int(len(idx)*(1.0-val_fraction))
        if cutoff<1 or cutoff>=len(frame): raise ValueError('Empty local training/validation')
        tr,va=idx[:cutoff],idx[cutoff:]
        X=frame[features].to_numpy(dtype=np.float64)
        y=le.transform(frame[label].astype(str).str.strip()).astype(np.int64)
        split.append((X[tr],y[tr],X[va],y[va]))
        Xtrain.append(X[tr])
    scaler=StandardScaler().fit(np.concatenate(Xtrain,axis=0))
    clients=[]
    for a,ya,b,yb in split:
        clients.append({'X_train':scaler.transform(a).astype(np.float32),'y_train':ya,
                        'X_val':scaler.transform(b).astype(np.float32),'y_val':yb})
    X_report=scaler.transform(global_valid[features].to_numpy(dtype=np.float64)).astype(np.float32)
    y_report=le.transform(global_valid[label]).astype(np.int64)
    return features,le,clients,X_report,y_report,scaler


def resource_state(cid,round_idx):
    patterns=[[.90,.88,.86,.84,.82],[.82,.76,.68,.60,.72],
              [.70,.66,.55,.42,.58],[.95,.92,.90,.88,.94],[.60,.58,.52,.48,.62]]
    base=patterns[cid%5][round_idx%5];offset=((cid%3)-1)*.04
    return {'cpu':float(np.clip(base+offset,.1,1.)),
            'memory':float(np.clip(base-offset/2,.1,1.)),
            'energy':float(np.clip(base-.03,.1,1.)),
            'bandwidth':float(np.clip(base+offset/2,.1,1.))}


def risk_state(cid,round_idx):
    r=[.20,.35,.50,.65,.80][(cid+round_idx)%5]
    return float(min(1.,r+.10)) if round_idx in (2,3) else float(r)


def feature_costs(features,base_costs=None):
    base_costs=base_costs or {}
    costs=np.array([float(base_costs.get(name,1.0)) for name in features],dtype=np.float64)
    if not np.isfinite(costs).all() or np.any(costs<=0):
        raise ValueError('Feature costs must be positive finite values')
    return costs


def capacity_budget(resources,weights,kmax):
    return float(sum(float(weights[k])*float(resources[k]) for k in ('cpu','memory','energy','bandwidth'))*kmax)


def quality_requirement(risk,qmin,qmax):
    if not (0<=risk<=1 and 0<=qmin<=qmax<=1): raise ValueError('Invalid risk/quality policy')
    return float(qmin+risk*(qmax-qmin))


def calc_local_mi(X,y,seed):
    if len(np.unique(y))<2: return np.zeros(X.shape[1],dtype=float)
    mi=mutual_info_classif(X,y,random_state=seed)
    return np.nan_to_num(mi,nan=0.,posinf=0.,neginf=0.)


def feature_rank(mi):
    mi=np.asarray(mi,dtype=float)
    return np.argsort(-mi,kind='stable')


def class_weights(y,n_classes):
    freq=np.bincount(np.asarray(y,dtype=np.int64),minlength=n_classes).astype(float)
    present=freq>0
    weights=np.zeros(n_classes,dtype=np.float32)
    if np.any(present):
        w=np.power(freq[present],-0.5);w/=w.mean()
        weights[present]=np.clip(w,.25,4.).astype(np.float32)
    return weights


def masked(X,mask):
    return np.asarray(X,dtype=np.float32)*np.asarray(mask,dtype=np.float32)[None,:]


def train_subset(state,X,y,mask,classes,device,epochs=3,batch_size=64,lr=.001,loss='balanced',seed=42):
    model=IDSMLP(X.shape[1],classes).to(device)
    model.load_state_dict(state)
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    criterion=(nn.CrossEntropyLoss(weight=torch.tensor(class_weights(y,classes),device=device))
               if loss=='balanced' else nn.CrossEntropyLoss())
    gen=torch.Generator().manual_seed(int(seed))
    data=TensorDataset(torch.from_numpy(masked(X,mask)),torch.from_numpy(np.asarray(y,dtype=np.int64)))
    loader=DataLoader(data,batch_size=batch_size,shuffle=True,generator=gen)
    model.train()
    start=time.perf_counter()
    for _ in range(epochs):
        for xb,yb in loader:
            xb=xb.to(device);yb=yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            criterion(model(xb),yb).backward()
            optimizer.step()
    if device.type=='mps':torch.mps.synchronize()
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()},time.perf_counter()-start


@torch.no_grad()
def evaluate(state,X,y,mask,classes,device,batch_size=2048):
    model=IDSMLP(X.shape[1],classes).to(device);model.load_state_dict(state);model.eval()
    pred=[]
    for j in range(0,len(y),batch_size):
        xb=torch.from_numpy(masked(X[j:j+batch_size],mask)).to(device)
        pred.append(model(xb).argmax(dim=1).cpu().numpy())
    p=np.concatenate(pred);labels=np.arange(classes)
    return {'accuracy':float(accuracy_score(y,p)),
            'macro_f1':float(f1_score(y,p,labels=labels,average='macro',zero_division=0)),
            'macro_precision':float(precision_score(y,p,labels=labels,average='macro',zero_division=0)),
            'macro_recall':float(recall_score(y,p,labels=labels,average='macro',zero_division=0))}


def mask_aware_aggregate(states,weights,masks,previous):
    """Eq (38)-(41): shared FedAvg; fc1 feature columns only selected clients.
    Unselected by every client -> previous global column unchanged.
    """
    if not states or len(states)!=len(weights) or len(states)!=len(masks):
        raise ValueError('Invalid client updates')
    if any(set(s)!=set(previous) for s in states):raise ValueError('Model key mismatch')
    n=previous['fc1.weight'].shape[1]
    if any(np.asarray(mask).shape!=(n,) for mask in masks):raise ValueError('Mask shape mismatch')
    weights=np.asarray(weights,dtype=float)
    if np.any(weights<=0):raise ValueError('Sample counts must be positive')
    den=float(weights.sum());out={}
    for key in previous:
        if key!='fc1.weight':
            out[key]=sum(st[key].float()*(float(weights[i])/den) for i,st in enumerate(states))
    cols=previous['fc1.weight'].float().clone()
    for j in range(n):
        idx=[i for i,m in enumerate(masks) if bool(m[j])]
        if idx:
            d=float(weights[idx].sum())
            cols[:,j]=sum(states[i]['fc1.weight'][:,j].float()*(float(weights[i])/d) for i in idx)
    out['fc1.weight']=cols
    return out


def fedavg(states,weights):
    den=float(sum(weights))
    if den<=0:raise ValueError('No valid sample weights')
    return {k:sum(s[k].float()*(w/den) for s,w in zip(states,weights)) for k in states[0]}


def make_mask(d,selected):
    mask=np.zeros(d,dtype=bool)
    mask[list(selected)]=True
    return mask


def select_retrained(client,global_state,context,trainer,max_candidate_trainings=12,
                     candidate_batch=4,max_additions=16,epsilon=.0001,
                     starting_features=16,mi_fallback=True):
    """Bounded retraining-based Eq34 greedy selector, with explicit deficit.

    trainer(mask) -> (quality,trained_state,seconds). All quality calculations
    MUST use client-local validation; each candidate is trained from SAME global
    state with SAME local seed. No frozen-model proxy screens away features.

    Note: bounded search does not establish global optimum or infeasibility.
    Optional MI prefix is a budget-feasible fallback only (not a valid Eq18
    solution when below quality target).
    """
    start=time.perf_counter()
    d=len(context['costs']);costs=np.asarray(context['costs'],dtype=float)
    rank=np.asarray(context['rank'],dtype=int);budget=float(context['budget'])
    kmin=int(context['kmin']);kmax=int(context['kmax']);target=float(context['target'])
    if len(rank)!=d or set(rank.tolist())!=set(range(d)):
        raise ValueError('Invalid feature rank')
    if not (1<=kmin<=kmax<=d):raise ValueError('Invalid feature bounds')
    if any(v<0 for v in (max_candidate_trainings,max_additions)) or candidate_batch<1:
        raise ValueError('Invalid training search limits')
    if not (np.isfinite(costs).all() and np.all(costs>0)):
        raise ValueError('Invalid feature costs')
    if not np.isfinite(budget) or budget<0:raise ValueError('Invalid budget')
    ranks={int(j):i for i,j in enumerate(rank)}
    # Cheapest allowed Kmin is feasible only if sum of Kmin lowest costs <= budget.
    cheapest=sorted(range(d),key=lambda j:(costs[j],ranks[j],j))[:kmin]
    if float(costs[cheapest].sum())>budget+1e-9:
        return None,None,{'status':'resource_infeasible_skip_update','resource_feasible':False,
                          'quality_met':False,'target':target,'quality_deficit':None,
                          'candidate_trainings':0,'training_seconds':0.,'selector_seconds':time.perf_counter()-start,
                          'stop_reason':'minimum_cardinality_over_budget','selected_features':0,
                          'selected_cost':0.,'budget':budget,'risk':context['risk'],
                          'resources':context['resources'],'skip_update':True}
    # Start with an MI-informed, budget-feasible subset; 16 features by default.
    init_target=max(kmin,min(starting_features,kmax))
    selected=[];running_cost=0.
    for j in rank:
        j=int(j)
        if len(selected)>=init_target:break
        if running_cost+costs[j]<=budget+1e-9:
            selected.append(j);running_cost+=costs[j]
    if len(selected)<kmin: selected=cheapest;running_cost=float(costs[selected].sum())
    selected=set(selected);mask=make_mask(d,selected)
    q,trained,seconds=trainer(mask)
    count=1;train_seconds=float(seconds)
    best=(q,float(running_cost),mask.copy(),trained)
    current_q=q;current_state=trained;additions=0
    stop='initial_quality_met' if q>=target else 'no_positive_retrained_gain'
    # Per-round same-state/seed candidate retraining gives measured marginal gains.
    # Bounded candidate batch drawn from top training-only MI remainder, NOT proxy.
    while current_q<target and len(selected)<kmax and count<max_candidate_trainings and additions<max_additions:
        remaining=[int(j) for j in rank if j not in selected and running_cost+costs[j]<=budget+1e-9]
        if not remaining:
            stop='resource_or_cardinality_cap';break
        # Cycle candidate shortlist across additions to avoid retrying the same
        # rejected features forever; include new features as masks evolve.
        evaluated=[]
        for j in remaining[:candidate_batch]:
            if count>=max_candidate_trainings:break
            candidate=mask.copy();candidate[j]=True
            candidate_q,candidate_state,t=trainer(candidate)
            count+=1;train_seconds+=float(t)
            gain=float(candidate_q-current_q)
            evaluated.append((gain/float(costs[j]),gain,int(j),float(candidate_q),candidate_state,float(t)))
        good=[r for r in evaluated if r[1]>epsilon]
        if not good:
            stop='candidate_training_budget_exhausted' if count>=max_candidate_trainings else 'no_positive_retrained_gain_in_shortlist'
            break
        # Highest marginal gain / cost; ties cheaper feature and lower index.
        good.sort(key=lambda r:(-r[0],costs[r[2]],r[2]))
        _,gain,j,current_q,current_state,_=good[0]
        selected.add(j);mask[j]=True;running_cost+=costs[j];additions+=1
        if (current_q>best[0]+1e-12 or (abs(current_q-best[0])<=1e-12 and running_cost<best[1])):
            best=(current_q,float(running_cost),mask.copy(),current_state)
        stop='quality_met' if current_q>=target else 'candidate_training_budget_exhausted' if count>=max_candidate_trainings else 'continuing'
    if current_q<target and count>=max_candidate_trainings:stop='candidate_training_budget_exhausted'
    if current_q<target and additions>=max_additions:stop='max_additions'
    # Retain best feasible candidate encountered, not necessarily final greedy path.
    q,cost,chosen,chosen_state=best
    if mi_fallback and q<target and count<max_candidate_trainings:
        # One independently trained high-capacity MI subset (not an assertion
        # that mask is quality-sufficient) can rescue proxy/greedy failures.
        fallback=[];total=0.
        for j in rank:
            if len(fallback)>=kmax:break
            if total+costs[int(j)]<=budget+1e-9:
                fallback.append(int(j));total+=costs[int(j)]
        fbmask=make_mask(d,fallback)
        if not np.array_equal(chosen,fbmask):
            fq,fs,ft=trainer(fbmask);count+=1;train_seconds+=float(ft)
            if fq>q+1e-12 or (abs(fq-q)<=1e-12 and total<cost):
                q,cost,chosen,chosen_state=float(fq),float(total),fbmask,fs
                stop+=';best_resource_feasible_MI_fallback'
    # Cost-reduction phase: when a feasible quality-sufficient mask has been
    # found, attempt actual retraining with one selected feature removed.
    # This helps approximate MINIMUM cost rather than stopping at first success.
    prune_count=0
    if q>=target and int(chosen.sum())>kmin and count<max_candidate_trainings:
        while count<max_candidate_trainings and int(chosen.sum())>kmin:
            viable=[]
            # Highest processing-cost feature first; limit exhaustive search.
            for j in sorted(np.flatnonzero(chosen), key=lambda j:(-costs[j],ranks[int(j)],int(j))):
                if count>=max_candidate_trainings:break
                candidate=chosen.copy();candidate[j]=False
                pq,ps,pt=trainer(candidate)
                count+=1;train_seconds+=float(pt)
                if pq>=target:
                    viable.append((float(costs[j]),float(pq),int(j),ps,candidate))
                if len(viable)>=candidate_batch:break
            if not viable:break
            # Among tried removals, remove highest cost, then highest quality.
            viable.sort(key=lambda x:(-x[0],-x[1],x[2]))
            saved,pq,j,ps,candidate=viable[0]
            chosen=candidate;q=pq;cost-=saved;chosen_state=ps;prune_count+=1
            stop='quality_met_backward_pruned'
    met=bool(q>=target)
    if met: status='quality_sufficient_resource_feasible_heuristic'
    else: status='quality_deficient_resource_feasible'
    if int(chosen.sum())<kmin or int(chosen.sum())>kmax or cost>budget+1e-8:
        raise AssertionError('Selected mask violates resource/cardinality constraints')
    return chosen,chosen_state,{'status':status,'resource_feasible':True,'quality_met':met,
            'target':target,'achieved_quality':float(q),'quality_deficit':float(max(0.,target-q)),
            'candidate_trainings':count,'training_seconds':train_seconds,
            'selector_seconds':time.perf_counter()-start,'stop_reason':stop,
            'greedy_additions':additions,'backward_prunings':prune_count,'selected_features':int(chosen.sum()),
            'selected_cost':float(cost),'budget':budget,'risk':context['risk'],
            'resources':context['resources'],'skip_update':False}


def code_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
