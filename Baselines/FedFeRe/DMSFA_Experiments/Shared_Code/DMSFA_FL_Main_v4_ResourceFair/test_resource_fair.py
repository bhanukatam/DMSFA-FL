"""Offline synthetic tests for resource-matched RF baseline. Never opens project data."""
from __future__ import annotations
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from resource_matched_baseline import select_ranked_budget_mask

def main():
    r=np.array([1,0,3,2]);costs=np.array([1.,2.,.7,.6])
    m=select_ranked_budget_mask(r,costs,1.9,kmin=2,kmax=4)
    assert np.flatnonzero(m).tolist()==[0,3]  # skip expensive rank-leading feature
    assert abs(costs[m].sum()-1.6)<1e-10
    assert select_ranked_budget_mask(r,costs,.5,kmin=2,kmax=4) is None
    try:
        select_ranked_budget_mask([0,0,1,2],costs,2.4,kmin=2,kmax=4)
    except ValueError:pass
    else:raise AssertionError('Non-permutation rank accepted')
    with TemporaryDirectory(prefix='dmsfa_resource_fair_synthetic_') as td:
        td=Path(td)
        data=td/'data/processed';(data/'clients').mkdir(parents=True);(data/'splits').mkdir()
        rng=np.random.default_rng(933)
        frames=[];cols=[f'f{i}' for i in range(39)]
        for cid in range(10):
            x=rng.normal(size=(48,39)).astype('float32')
            y=np.where(x[:,0]+x[:,1]+rng.normal(scale=.5,size=len(x))>0,'attack','normal')
            f=pd.DataFrame(x,columns=cols);f['Label']=y
            f.to_csv(data/'clients'/f'client_{cid:02d}.csv',index=False)
            frames.append(f)
        all_train=pd.concat(frames,ignore_index=True)
        all_train.to_csv(data/'splits/train.csv',index=False)
        all_train.sample(75,random_state=9).to_csv(data/'splits/validation.csv',index=False)
        src=Path(__file__).parent
        cmd=[sys.executable,str(src/'run_dmsfa_fl.py'),'--data-dir',str(data),
          '--output-root',str(td/'result'),'--resource-fair-only','--rounds','1','--epochs','1',
          '--baseline-features','28','--candidate-trainings','4','--candidate-batch','2',
          '--min-features','2','--starting-features','5','--max-clients','2',
          '--rf-trees','5','--device','cpu','--torch-threads','1','--run-tag','synthetic']
        process=subprocess.run(cmd,cwd=td,capture_output=True,text=True,timeout=180)
        if process.returncode:
            print(process.stdout,process.stderr)
            raise AssertionError('Synthetic federated resource comparison failed')
        results=list((td/'result').glob('*/final_validation_summary.csv'))
        assert len(results)==1
        root=results[0].parent
        assert (root/'RUN_COMPLETE.txt').exists()
        summ=pd.read_csv(results[0])
        assert set(summ.method)=={'Random Forest Importance','RF-ResourceMatched',
          'DMSFA-FL-Revised','DMSFA-FL-QualityFirst'}
        client=pd.read_csv(root/'client_round_metrics.csv')
        for method in ('RF-ResourceMatched','DMSFA-FL-QualityFirst','DMSFA-FL-Revised'):
            r=client[client.method==method]
            assert not r.empty
            assert (r.feature_cost<=r.feature_budget+1e-7).all()
        assert client[client.method=='RF-ResourceMatched'].selected_features.max()<=39
        score_script=Path(__file__).parents[2]/'Experiment_02/Code/e2_resource_fair_scorecard.py'
        pp=subprocess.run([sys.executable,str(score_script),'--results',str(root)],
                          cwd=td,capture_output=True,text=True,timeout=30)
        if pp.returncode:
            print(pp.stdout,pp.stderr)
            raise AssertionError('Synthetic scorecard failed')
        assert (root/'Scorecard_ResourceFair/resource_fair_report.md').is_file()
    print('PASS: RF ranked budget-prefix with nonuniform costs and infeasibility')
    print('PASS: validation-only paired synthetic FL with v3, v4, fixed28 RF, budget-matched RF')
    print('PASS: strict resource caps, mask-aware aggregation, independent certification scorecard')
    print('NO REAL DATASETS OR HELD-OUT TEST DATA ACCESSED')
if __name__=='__main__':main()
