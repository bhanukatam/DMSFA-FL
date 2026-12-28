#!/usr/bin/env python3
"""Synthetic data fixture for v4 read_data + Eq18 one-client end-to-end; no project data."""
import json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent

def smoke():
    with tempfile.TemporaryDirectory(prefix='eq18_fixture_') as tmp:
        root=Path(tmp);base=root/'synthetic'/'splits';base.mkdir(parents=True)
        clients_dir=root/'synthetic'/'clients';clients_dir.mkdir()
        rng=np.random.default_rng(1)
        cols=[f'feature_{i}' for i in range(39)]
        frames=[]
        for cid in range(10):
            x=rng.normal(size=(40,39)).astype(float)
            y=np.array(['BENIGN','ATTACK']*20)
            df=pd.DataFrame(x,columns=cols);df['Label']=y
            df.to_csv(clients_dir/f'client_{cid:02d}.csv',index=False)
            frames.append(df)
        pd.concat(frames,ignore_index=True).to_csv(base/'train.csv',index=False)
        frames[0].iloc[:25].to_csv(base/'validation.csv',index=False)
        (base/'test.csv').write_text('POISONED_TEST_MUST_NOT_BE_READ\n')
        args=[sys.executable,str(HERE/'run_eq18_single_client_integration.py'),
            '--data-dir',str(root/'synthetic'),'--output-root',str(root/'output'),
            '--device','cpu','--seed','42','--client-id','0','--epochs','1',
            '--candidate-trainings','3','--no-full-reference','--torch-threads','1']
        p=subprocess.run(args,text=True,capture_output=True,check=True)
        folder=root/'output'/'seed42_client0_round1_fresh_1e_cand3'
        assert (folder/'RUN_COMPLETE.txt').exists(),p.stdout
        result=json.loads((folder/'EQ18_SINGLE_CLIENT_SUMMARY.json').read_text())
        assert result['classes_total']==2 and result['features_total']==39
        assert 0<result['candidate_trainings']<=3
        assert result['certification_calls']==int(result['selection_quality'] is not None)
        assert result['global_update_action'] in ('global_unchanged_skip_update','single_client_mask_aware_aggregation')
        assert not result['globally_optimal']
        assert result['data_scope'].endswith('TEST not opened')
        p2=subprocess.run(args+['--resume'],capture_output=True,text=True,check=True)
        assert 'SKIP Eq18 completed' in p2.stdout
        print('PASS Eq18 synthetic E2/E12-style 10-client split/scaler + single-client real training, 39 columns, manifest, resume')
        print('PASS poisoned held-out TEST fixture never opened')

if __name__=='__main__':smoke()
