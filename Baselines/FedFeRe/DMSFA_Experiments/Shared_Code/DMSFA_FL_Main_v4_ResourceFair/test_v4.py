"""Quality-first v4 mathematical and paired synthetic end-to-end tests."""
from __future__ import annotations
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from quality_first_formulation import quality_first_utility,select_quality_first_retrained


def self_test_v4():
    # Direct quality reward and risk-weighted absolute violation, hard cost.
    x=quality_first_utility(.4,2,3,.6,.5,.005,.75)
    assert abs(x-(.4-.005*2/3-.75*1.5*.2))<1e-12
    assert quality_first_utility(.55,2,3,.6,.8) < quality_first_utility(.55,2,3,.6,.1)
    try:
        quality_first_utility(.4,2,0,.6,.5)
    except ValueError:pass
    else:raise AssertionError('Zero budget must be rejected')
    values={frozenset((0,1)):.25,frozenset((0,1,2)):.43,
            frozenset((0,1,3)):.50,frozenset((0,1,2,3)):.42}
    queried=[]
    def trained(mask):
        z=frozenset(np.flatnonzero(mask).tolist());queried.append(z)
        return values.get(z,.15),{'mask':z},.01
    context={'costs':np.ones(4),'rank':np.arange(4),'budget':3.,
             'kmin':2,'kmax':4,'target':.6,'risk':.7,
             'resources':{'cpu':.8,'memory':.8,'energy':.8,'bandwidth':.8}}
    mask,st,p=select_quality_first_retrained(None,context,trained,
          max_candidate_trainings=8,candidate_batch=2,starting_features=2,
          max_swaps=2,w_cost=.005,w_deficit=.75)
    assert set(np.flatnonzero(mask))=={0,1,3},(mask,p,queried)
    assert p['resource_feasible'] and not p['quality_met']
    assert abs(p['quality_deficit']-.1)<1e-9
    assert p['selected_cost']<=context['budget']
    context['budget']=1.
    mask,st,p=select_quality_first_retrained(None,context,trained,
          max_candidate_trainings=4,starting_features=2)
    assert mask is None and p['status']=='resource_infeasible_skip_update'
    # Matched v3/v4 scoring on synthetic multiclass-like, ten-client CSVs.
    with TemporaryDirectory(prefix='dmsfa_v4_synthetic_') as td:
        td=Path(td)
        data=td/'data/processed'; (data/'splits').mkdir(parents=True)
        (data/'clients').mkdir(parents=True)
        rng=np.random.default_rng(761)
        frames=[]; cols=[f'f{i}' for i in range(39)]
        for cid in range(10):
            x=rng.normal(size=(48,39)).astype('float32')
            y=np.where(x[:,0]+x[:,1]+rng.normal(scale=.3,size=len(x))>0,'attack','normal')
            frame=pd.DataFrame(x,columns=cols);frame['Label']=y
            frame.to_csv(data/'clients'/f'client_{cid:02d}.csv',index=False)
            frames.append(frame)
        train=pd.concat(frames,ignore_index=True)
        train.to_csv(data/'splits/train.csv',index=False)
        train.sample(75,random_state=8).to_csv(data/'splits/validation.csv',index=False)
        script=Path(__file__).with_name('run_dmsfa_fl.py')
        cmd=[sys.executable,str(script),'--data-dir',str(data),
             '--output-root',str(td/'result'),'--compare-quality-first',
             '--rounds','1','--epochs','1','--max-clients','2','--candidate-trainings','5',
             '--candidate-batch','2','--min-features','2','--starting-features','5',
             '--device','cpu','--torch-threads','1','--run-tag','synthetic']
        r=subprocess.run(cmd,cwd=td,capture_output=True,text=True,timeout=120)
        if r.returncode:
            print(r.stdout,r.stderr)
            raise AssertionError('Quality-first full FL synthetic run failed')
        paths=list((td/'result').glob('*/final_validation_summary.csv'))
        assert len(paths)==1
        df=pd.read_csv(paths[0]);assert set(df.method)=={'DMSFA-FL-Revised','DMSFA-FL-QualityFirst'}
        assert df.global_union_macro_f1.between(0,1).all()
        assert (paths[0].parent/'RUN_COMPLETE.txt').is_file()
        manifest=pd.read_json(paths[0].parent/'manifest.json',typ='series')
        assert 'quality_first_formulation' in manifest['source_sha256']
    print('PASS: v4 quality-first utility, risk penalty, strict resource cap, retrained gains')
    print('PASS: synthetic side-by-side v3/v4 federated training with isolated outputs')
    print('NO REAL PROJECT DATA OR HELD-OUT TEST DATA ACCESSED')

if __name__=='__main__':self_test_v4()
