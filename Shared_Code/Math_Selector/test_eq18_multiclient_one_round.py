#!/usr/bin/env python3
"""Fully synthetic 10-client fixture. No real DMSFA project dataset is opened."""
import json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent

def test():
    with tempfile.TemporaryDirectory(prefix='eq18_multiclient_fixture_') as dirname:
        root=Path(dirname)
        (root/'synthetic/clients').mkdir(parents=True)
        (root/'synthetic/splits').mkdir(parents=True)
        rng=np.random.default_rng(1729)
        cols=[f'feature_{i}' for i in range(39)]
        frames=[]
        for cid in range(10):
            df=pd.DataFrame(rng.normal(size=(40,39)),columns=cols)
            df['Label']=['BENIGN','ATTACK']*20
            df.to_csv(root/'synthetic/clients'/f'client_{cid:02}.csv',index=False)
            frames.append(df)
        pd.concat(frames,ignore_index=True).to_csv(root/'synthetic/splits/train.csv',index=False)
        frames[0].iloc[:20].to_csv(root/'synthetic/splits/validation.csv',index=False)
        (root/'synthetic/splits/test.csv').write_text('POISONED_TEST_SHOULD_NEVER_OPEN\n')
        base=[sys.executable,str(HERE/'run_eq18_multiclient_one_round.py'),
              '--data-dir',str(root/'synthetic'),'--output-root',str(root/'results'),
              '--state-source','fresh','--client-ids','0,1','--seed','42','--epochs','1',
              '--candidate-trainings','3','--no-full-reference','--torch-threads','1','--device','cpu']
        outputs=[]
        for target,name in [(0.0,'synthetic_q_zero'),(1.0,'synthetic_q_one')]:
            cmd=base+['--run-name',name,'--quality-min',str(target),'--quality-max',str(target)]
            p=subprocess.run(cmd,text=True,capture_output=True,check=True)
            folder=root/'results'/name
            assert (folder/'RUN_COMPLETE.txt').is_file(),p.stdout
            d=json.loads((folder/'EQ18_MULTICLIENT_SUMMARY.json').read_text())
            assert d['n_clients']==2 and d['features']==39 and d['classes']==2
            assert len(d['clients'])==2 and d['total_candidate_trainings']<=6
            assert all(0<=r['candidate_trainings']<=3 for r in d['clients'])
            assert all(not r['globally_optimal'] for r in d['clients'])
            assert d['test_access'].startswith('No held-out TEST accessed')
            if target==0:
                assert d['n_accepted']==2 and d['aggregation_action']=='mask_aware_aggregation_of_only_accepted_clients',d
            else:
                assert d['n_accepted']==0 and d['global_before_sha256']==d['global_after_sha256'],d
            p2=subprocess.run(cmd+['--resume'],text=True,capture_output=True,check=True)
            assert 'SKIP already completed' in p2.stdout
            outputs.append((name,d['n_accepted'],d['n_rejected']))
        print('PASS synthetic 10-client loader, 2-client shared frozen global, one aggregation step')
        print('PASS independent certification gating: accept both at q=0; reject both at q=1')
        print('PASS no-client aggregation unchanged, exact safe resume, budget/quality checks, TEST poison')
        print('PASS outputs',outputs)

if __name__=='__main__':test()
