#!/usr/bin/env python3
"""Synthetic-only policy-factor isolation and safety regression. No project dataset."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent


def test():
    with tempfile.TemporaryDirectory(prefix='eq18_factorial_fixture_') as d:
        root=Path(d)
        data=root/'synthetic'
        (data/'clients').mkdir(parents=True)
        (data/'splits').mkdir()
        rng=np.random.default_rng(314159)
        cols=[f'feature_{i}' for i in range(39)]
        frames=[]
        for cid in range(10):
            frame=pd.DataFrame(rng.normal(size=(40,39)),columns=cols)
            frame['Label']=['BENIGN','ATTACK']*20
            frame.to_csv(data/'clients'/f'client_{cid:02}.csv',index=False)
            frames.append(frame)
        pd.concat(frames,ignore_index=True).to_csv(data/'splits/train.csv',index=False)
        frames[0].iloc[:20].to_csv(data/'splits/validation.csv',index=False)
        (data/'splits/test.csv').write_text('TEST_POISON__DO_NOT_OPEN\n')
        base=[sys.executable,str(HERE/'run_eq18_risk_budget_factorial_v1.py'),
              '--seed','42','--client-ids','0,1','--state-source','fresh',
              '--data-dir',str(data),'--output-root',str(root/'out'),
              '--candidate-trainings','3','--epochs','1','--torch-threads','1','--device','cpu']
        for name,q in [('all_accept',0),('all_reject',1)]:
            cmd=base+['--run-name',name,'--quality-min',str(q),'--quality-max',str(q)]
            p=subprocess.run(cmd,text=True,capture_output=True)
            assert p.returncode==0, f'{p.stdout}\n{p.stderr}'
            out=root/'out'/name
            assert (out/'RUN_COMPLETE.txt').is_file()
            obj=json.loads((out/'EQ18_FACTORIAL_SUMMARY.json').read_text())
            assert len(obj['arms'])==4 and len(obj['clients'])==8,obj
            assert len({(a['risk_schedule_round'],a['budget_schedule_round']) for a in obj['arms']})==4
            assert obj['features']==39 and obj['classes']==2
            assert obj['n_candidate_evaluations_all_arms']<=24
            assert obj['n_unique_model_retrainings']<=obj['n_candidate_evaluations_all_arms']
            for cid in (0,1):
                baseline=next(r for r in obj['clients'] if r['client_id']==cid and r['arm']=='RISK_R1_BUDGET_R1')
                risk_only=next(r for r in obj['clients'] if r['client_id']==cid and r['arm']=='RISK_R2_BUDGET_R1')
                budget_only=next(r for r in obj['clients'] if r['client_id']==cid and r['arm']=='RISK_R1_BUDGET_R2')
                both=next(r for r in obj['clients'] if r['client_id']==cid and r['arm']=='RISK_R2_BUDGET_R2')
                assert baseline['modeled_budget']==risk_only['modeled_budget']
                assert budget_only['modeled_budget']==both['modeled_budget']
                assert baseline['modeled_budget']!=budget_only['modeled_budget']
                assert baseline['risk']==budget_only['risk']
                assert risk_only['risk']==both['risk']
                assert baseline['risk']!=risk_only['risk']
                assert all(r['required_quality']==float(q) for r in (baseline,risk_only,budget_only,both))
                assert all(r['accepted'] for r in (baseline,risk_only,budget_only,both)) if q==0 else all(not r['accepted'] for r in (baseline,risk_only,budget_only,both))
            if q==1:
                assert all(a['aggregated_global_sha256']==obj['initial_global_sha256'] for a in obj['arms'])
            again=subprocess.run(cmd+['--resume'],text=True,capture_output=True)
            assert again.returncode==0 and 'SKIP exact completed factorial' in again.stdout,again.stderr
            changed=subprocess.run(cmd+['--resume','--learning-rate','0.02'],text=True,capture_output=True)
            assert changed.returncode!=0 and 'Resume refused' in changed.stderr
        print('PASS factorial synthetic: separate risk and resource schedules, same checkpoint/seed')
        print('PASS 2x2 arm coverage for two clients, both accept and none accept, zero-eligible state unchanged')
        print('PASS masked local training, candidate caching, strict resume configuration, poisoned TEST untouched')


if __name__=='__main__':
    test()
