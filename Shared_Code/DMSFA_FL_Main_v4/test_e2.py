#!/usr/bin/env python3
"""E2 selector and integrated seven-arm synthetic no-project-data test."""
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from e2_wrappers import safe_selector_subsets,select_ffs,select_bfe,select_ga,fixed_cardinality_crossover

class SimpleOracle:
    def __init__(self):self.count=0
    def score(self,idx):
        self.count+=1
        # Known beneficial feature = 0; otherwise favor more features only as tie breaker.
        return (0.5 if 0 in idx else .2)+len(idx)*.00001


def self_test_e2():
    rng=np.random.default_rng(77);d=39;rank=np.arange(d);k=5
    assert len(select_ffs(SimpleOracle(),rank,k,3))==k
    assert len(select_bfe(SimpleOracle(),rank,k,3))==k
    # The GA uses a bounded number of evaluations, common K, deterministic seed.
    ga=select_ga(SimpleOracle(),rank,k,6,3,77)
    assert len(ga)==k and len(set(ga))==k
    a=np.zeros(d,bool);a[:k]=True
    b=np.zeros(d,bool);b[-k:]=True
    assert fixed_cardinality_crossover(a,b,k,rng).sum()==k
    with TemporaryDirectory(prefix='dmsfa_e2_test_') as td:
        td=Path(td);data=td/'data'/'processed'
        (data/'splits').mkdir(parents=True)
        (data/'clients').mkdir(parents=True)
        cols=[f'f{i}' for i in range(d)];frames=[]
        for cid in range(10):
            x=rng.normal(size=(48,d)).astype(np.float32)
            y=np.where(x[:,0]+x[:,1]+rng.normal(scale=.3,size=48)>0,'attack','benign')
            df=pd.DataFrame(x,columns=cols);df['Label']=y
            df.to_csv(data/'clients'/f'client_{cid:02d}.csv',index=False)
            frames.append(df)
        tr=pd.concat(frames,ignore_index=True)
        tr.to_csv(data/'splits/train.csv',index=False)
        # Synthetic independent reporting set; not used by feature selectors.
        v=tr.sample(60,random_state=812)
        v.to_csv(data/'splits/validation.csv',index=False)
        runner=Path(__file__).resolve().with_name('run_dmsfa_fl.py')
        cmd=[sys.executable,str(runner),'--data-dir',str(data),
           '--output-root',str(td/'results'),'--all-e2','--rounds','1','--epochs','1',
           '--candidate-trainings','2','--candidate-batch','1','--min-features','2',
           '--starting-features','4','--baseline-features','5','--device','cpu',
           '--torch-threads','1','--rf-trees','5', '--wrapper-train-rows','100',
           '--wrapper-valid-rows','40','--wrapper-epochs','1','--wrapper-evals','5',
           '--wrapper-width','1','--ga-population','3','--ga-generations','2']
        res=subprocess.run(cmd,capture_output=True,text=True,cwd=td,timeout=180)
        if res.returncode:
            print(res.stdout);print(res.stderr)
            raise RuntimeError(f'E2 seven-method smoke failed {res.returncode}')
        outputs=list((td/'results').glob('*/final_validation_summary.csv'))
        assert len(outputs)==1
        df=pd.read_csv(outputs[0]);expected={'Full-Feature','FFS','BFE','GA',
            'Mutual Information','Random Forest Importance','DMSFA-FL-Revised'}
        assert set(df['method'])==expected
        assert df.global_union_macro_f1.between(0,1).all()
        assert (outputs[0].parent/'e2_wrapper_selection_metrics.json').exists()
        assert (outputs[0].parent/'e2_instrumentation_metrics.csv').exists()
        assert (outputs[0].parent/'RUN_COMPLETE.txt').exists()
    print('PASS: E2 bounded FFS/BFE/GA mask structure; all seven E2 arms synthetic FL')
    print('NO REAL PROJECT DATA OR HELD-OUT TEST DATA ACCESSED')

if __name__=='__main__':self_test_e2()
