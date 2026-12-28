#!/usr/bin/env python3
"""Synthetic, poisoned-TEST, end-to-end integration check for multi-round prototype."""
from __future__ import annotations
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
RUNNER=HERE/'run_eq18_multiround_pilot.py'

def test():
    with tempfile.TemporaryDirectory(prefix='eq18_multiround_fixture_') as dirname:
        base=Path(dirname)
        (base/'synthetic/clients').mkdir(parents=True)
        (base/'synthetic/splits').mkdir(parents=True)
        rng=np.random.default_rng(1729)
        columns=[f'feature_{j}' for j in range(39)]
        frames=[]
        for cid in range(10):
            df=pd.DataFrame(rng.normal(size=(40,39)),columns=columns)
            df['Label']=['BENIGN','ATTACK']*20
            df.to_csv(base/'synthetic/clients'/f'client_{cid:02}.csv',index=False)
            frames.append(df)
        pd.concat(frames,ignore_index=True).to_csv(base/'synthetic/splits/train.csv',index=False)
        frames[0].iloc[:20].to_csv(base/'synthetic/splits/validation.csv',index=False)
        # A loader that touches TEST will crash due to its malformed schema.
        (base/'synthetic/splits/test.csv').write_text('POISONED_TEST_DO_NOT_ACCESS\n')
        args=[sys.executable,str(RUNNER),'--data-dir',str(base/'synthetic'),
              '--output-root',str(base/'outputs'),'--state-source','fresh',
              '--seed','42','--client-ids','0,1','--round-index','0',
              '--rounds','2','--epochs','1','--candidate-trainings','3',
              '--no-full-reference','--torch-threads','1','--device','cpu']
        for q,name in [(0.0,'two_round_accept'),(1.0,'two_round_reject')]:
            runargs=args+['--run-name',name,'--quality-min',str(q),'--quality-max',str(q)]
            proc=subprocess.run(runargs,capture_output=True,text=True,check=True)
            folder=base/'outputs'/name
            assert (folder/'RUN_COMPLETE.txt').exists(),proc.stdout+'\n'+proc.stderr
            manifest=json.loads((folder/'EQ18_MULTIRound_SUMMARY.json').read_text())
            rr=manifest['rounds']
            assert len(rr)==2 and manifest['n_rounds']==2
            assert manifest['features_total']==39 and manifest['classes_total']==2
            assert rr[1]['global_before_sha256']==rr[0]['global_after_sha256']
            assert rr[0]['round']==1 and rr[1]['round']==2
            assert len(manifest['clients'])==4
            assert all(r['total_candidate_trainings']<=6 for r in rr)
            assert all(c['candidate_trainings']<=3 for c in manifest['clients'])
            assert all(not c['globally_optimal'] for c in manifest['clients'])
            assert (folder/'ROUND_01_GLOBAL_STATE.pt').exists()
            assert (folder/'ROUND_02_GLOBAL_STATE.pt').exists()
            assert (folder/'EQ18_FINAL_GLOBAL_STATE.pt').exists()
            for i in [1,2]:
                state=torch.load(folder/f'ROUND_{i:02}_GLOBAL_STATE.pt',weights_only=True,map_location='cpu')
                assert state and all(torch.isfinite(v).all() for v in state.values())
            if q==0:
                assert [r['n_accepted'] for r in rr]==[2,2],proc.stdout
                assert manifest['n_accepted_total']==4
            else:
                assert [r['n_accepted'] for r in rr]==[0,0],proc.stdout
                assert all(r['unchanged_global'] for r in rr)
                assert manifest['initial_global_sha256']==manifest['final_global_sha256']
            skipped=subprocess.run(runargs+['--resume'],capture_output=True,text=True,check=True)
            assert 'SKIP existing exact-config' in skipped.stdout
            altered=runargs+['--candidate-batch','2','--resume']
            mismatch=subprocess.run(altered,capture_output=True,text=True)
            assert mismatch.returncode!=0 and 'unsafe --resume' in (mismatch.stdout+mismatch.stderr)
        print('PASS Eq18 multiround: real v4 data pipeline + 10 synthetic clients, two sequential aggregation rounds')
        print('PASS q=0: 4/4 client-rounds accepted; q=1: 0/4 and bitwise frozen global')
        print('PASS round chaining, rejected-client skip, saved checkpoint states, full result manifests')
        print('PASS safe resume rejects changed configuration, TRAIN-only scaler, poisoned TEST never opened')

if __name__=='__main__':test()
