#!/usr/bin/env python3
"""No real project data; unit tests + miniature complete FL smoke run."""
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from dmsfa_core import (IDSMLP,capacity_budget,quality_requirement,feature_rank,
                        select_retrained,mask_aware_aggregate,read_data)


def self_test():
    assert IDSMLP(39,34)(torch.zeros(2,39)).shape==(2,34)
    assert quality_requirement(.5,.5,.7)==.6
    assert abs(capacity_budget({'cpu':1,'memory':1,'energy':1,'bandwidth':1},
                               {'cpu':.35,'memory':.25,'energy':.2,'bandwidth':.2},39)-39)<1e-9
    # A trained-candidate oracle correctly finds gains that a frozen model
    # mistakenly rejected in the previous client-7 diagnostic.
    table={frozenset((0,1)):0.30,frozenset((0,1,2)):0.31,
           frozenset((0,1,3)):0.36, frozenset((0,1,2,3)):0.34}
    def trained_oracle(mask):
        return table.get(frozenset(np.flatnonzero(mask).tolist()),.10),{'state':True},.001
    ctx={'costs':np.ones(4), 'rank':np.arange(4),'budget':4.0,'kmin':2,'kmax':4,
         'target':.35,'risk':.5,'resources':{'cpu':1,'memory':1,'energy':1,'bandwidth':1}}
    mask,state,meta=select_retrained(None,None,ctx,trained_oracle,
         max_candidate_trainings=10,candidate_batch=2,max_additions=2,
         starting_features=2,mi_fallback=False)
    assert meta['quality_met'] and int(mask.sum())==3 and mask[3]
    assert meta['status']=='quality_sufficient_resource_feasible_heuristic'
    # If no candidate reaches the absolute quality policy, report deficit.
    ctx['target']=.90
    mask,state,meta=select_retrained(None,None,ctx,trained_oracle,
         max_candidate_trainings=8,candidate_batch=2,max_additions=2,
         starting_features=2,mi_fallback=False)
    assert not meta['quality_met'] and meta['quality_deficit']>.0
    assert meta['status']=='quality_deficient_resource_feasible'
    ctx['budget']=1.0
    m,s,info=select_retrained(None,None,ctx,trained_oracle,starting_features=2)
    assert m is None and info['status']=='resource_infeasible_skip_update'
    # Three-layer MLP: unused input column retained; shared parameters FedAvg.
    prev={k:torch.zeros_like(v) for k,v in IDSMLP(3,2).state_dict().items()}
    prev['fc1.weight'][:,2]=7.
    a={k:torch.ones_like(v) for k,v in prev.items()}
    b={k:torch.full_like(v,3.) for k,v in prev.items()}
    agg=mask_aware_aggregate([a,b],[1,3],
                  [np.array([1,0,0],bool),np.array([0,1,0],bool)],prev)
    assert torch.allclose(agg['fc1.weight'][:,0],torch.ones(64))
    assert torch.allclose(agg['fc1.weight'][:,1],torch.full((64,),3.))
    assert torch.allclose(agg['fc1.weight'][:,2],torch.full((64,),7.))
    assert torch.allclose(agg['fc2.weight'],torch.full_like(agg['fc2.weight'],2.5))

    # Synthetic CSVs: split/scaler and full multi-method FL smoke test.
    with TemporaryDirectory(prefix='dmsfa_main_test_') as td:
        td=Path(td)
        data=td/'data'/'processed';(data/'clients').mkdir(parents=True)
        (data/'splits').mkdir(parents=True)
        rng=np.random.default_rng(42);cols=[f'f{i}' for i in range(39)]
        all_clients=[]
        for cid in range(10):
            x=rng.normal(size=(34,39)).astype(np.float32)
            y=np.where(x[:,0]+x[:,1]>0,'attack','benign')
            frame=pd.DataFrame(x,columns=cols);frame['Label']=y
            frame.to_csv(data/'clients'/f'client_{cid:02d}.csv',index=False)
            all_clients.append(frame)
        train=pd.concat(all_clients,ignore_index=True)
        train.to_csv(data/'splits/train.csv',index=False)
        valid=train.sample(40,random_state=1)
        valid.to_csv(data/'splits/validation.csv',index=False)
        features,le,clients,Xv,yv,scaler=read_data(data,42,limit_clients=2)
        assert len(features)==39 and len(clients)==2
        assert np.abs(np.concatenate([c['X_train'] for c in clients]).mean(axis=0)).max()<1e-4
        # Make sure label schema includes both classes even with partial training.
        assert len(le.classes_)==2
        runner=Path(__file__).resolve().with_name('run_dmsfa_fl.py')
        command=[sys.executable,str(runner),'--data-dir',str(data),
             '--output-root',str(td/'results'),'--all-e1','--rounds','1','--epochs','1',
             '--max-clients','2','--candidate-trainings','3','--candidate-batch','2',
             '--min-features','2','--starting-features','5','--baseline-features','5',
             '--device','cpu','--torch-threads','1','--rf-trees','10']
        result=subprocess.run(command,capture_output=True,text=True,cwd=td,timeout=120)
        if result.returncode:
            print(result.stdout)
            print(result.stderr)
            raise AssertionError(f'End-to-end synthetic FL failed: {result.returncode}')
        paths=list((td/'results').glob('*/final_validation_summary.csv'))
        assert len(paths)==1
        summary=pd.read_csv(paths[0])
        assert set(summary.method)=={'Full-Feature','Mutual Information','Random Forest Importance','DMSFA-FL-Revised'}
        assert summary['global_union_macro_f1'].between(0,1).all()
        assert (paths[0].parent/'RUN_COMPLETE.txt').is_file()
        assert (paths[0].parent/'manifest.json').is_file()
    print('PASS: Eq18 resource/quality, retrained Eq34 utility, mask-aware aggregation, no-leak synthetic preprocessing')
    print('PASS: synthetic end-to-end 4-method federated training and output verification')
    print('NO REAL PROJECT DATA OR HELD-OUT TEST DATA WAS ACCESSED')

if __name__=='__main__':self_test()
