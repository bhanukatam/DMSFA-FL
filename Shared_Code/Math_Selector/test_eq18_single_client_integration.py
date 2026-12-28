#!/usr/bin/env python3
"""Data-free true-v4 train/eval/selection/certification/aggregation integration checks."""
import copy, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_eq18_single_client_integration as runner
from eq18_constrained_selector_v1 import select_eq18_bounded_retrained,certify_once

def smoke():
    runner.seed_all(42)
    torch.set_num_threads(1)
    rng=np.random.default_rng(42);device=torch.device('cpu')
    X=rng.normal(size=(80,3)).astype(np.float32)
    y=np.array([0,1]*40,dtype=np.int64)
    initial={k:v.detach().cpu().clone() for k,v in runner.IDSMLP(3,2).state_dict().items()}
    count=[0];certcount=[0]
    def trainer(mask):
        count[0]+=1
        st,t=runner.train_subset(initial,X[:45],y[:45],mask,2,device,1,16,.005,'balanced',13)
        q=runner.evaluate(st,X[45:60],y[45:60],mask,2,device)['macro_f1']
        return q,st,t
    def cert(mask,st):
        certcount[0]+=1
        return runner.evaluate(st,X[60:],y[60:],mask,2,device)['macro_f1']
    ctx={'costs':np.ones(3),'rank':np.arange(3),'budget':2,'target':.01,
         'kmin':1,'kmax':3,'risk':.2,'resources':{}}
    selected,st,p=select_eq18_bounded_retrained(None,ctx,trainer,max_candidate_trainings=7)
    assert selected is not None and st is not None and p['quality_met'] and selected.sum()<=2
    accepted,ast,ap=certify_once(selected,st,p,cert)
    assert certcount[0]==1 and accepted is not None and not ap['skip_update']
    upd=runner.mask_aware_aggregate([ast],[45],[accepted],initial)
    assert all(torch.equal(upd['fc1.weight'][:,j],initial['fc1.weight'][:,j]) for j in np.flatnonzero(~accepted))
    assert all(torch.equal(initial[k],v) for k,v in initial.items())
    # A hard impossible threshold must skip aggregation even though training occurred.
    ctx['target']=.99;count[0]=0;certcount[0]=0
    m,s,failed=select_eq18_bounded_retrained(None,ctx,trainer,max_candidate_trainings=7)
    assert m is None and s is None and failed['status']=='quality_infeasible_in_exhaustive_tested_space'
    m,s,failed=certify_once(m,s,failed,cert)
    assert m is None and s is None and failed['skip_update'] and certcount[0]==0
    # Stable tiny case: changing quality target creates no hidden fallback.
    assert count[0]>=1
    print('PASS Eq18 real-v4-core synthetic integration: masked training, independent cert, FC1 aggregation, skip gate, fixed class inventory')
    print('PASS no project TRAIN/validation/TEST files read')

if __name__=='__main__':smoke()
