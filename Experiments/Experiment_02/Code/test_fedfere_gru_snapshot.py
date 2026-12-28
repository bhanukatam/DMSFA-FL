#!/usr/bin/env python3
"""Fast synthetic integrity tests; NO CICIoT2023 or held-out TEST read."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import subprocess
import sys
import numpy as np
import pandas as pd

RUNNER=Path(__file__).with_name('run_fedfere_gru_snapshot.py')
REPORTER=Path(__file__).with_name('aggregate_fedfere_gru_snapshot.py')

def call(args):
    p=subprocess.run([sys.executable,str(RUNNER),*args],capture_output=True,text=True,timeout=180)
    if p.returncode:
        print(p.stdout, p.stderr)
        raise RuntimeError(f'Unexpected exit {p.returncode}')
    return p.stdout

def test():
    with TemporaryDirectory(prefix='one_step_gru_synthetic_') as tmp:
        tmp=Path(tmp);data=tmp/'processed';(data/'splits').mkdir(parents=True)
        (data/'clients').mkdir()
        rng=np.random.default_rng(2026);feats=[f'f{j:02d}' for j in range(39)]
        frames=[]
        for cid in range(10):
            labels=np.tile(['a','b','c'],20)
            rng.shuffle(labels)
            x=rng.standard_normal((len(labels),39))
            x[:,0]+=np.where(labels=='a',1.0,0.)
            f=pd.DataFrame(x,columns=feats);f['Label']=labels
            f.to_csv(data/'clients'/f'client_{cid:02d}.csv',index=False)
            frames.append(f)
        train=pd.concat(frames,ignore_index=True)
        train.to_csv(data/'splits/train.csv',index=False)
        train.sample(60,random_state=13).to_csv(data/'splits/validation.csv',index=False)
        test_file=data/'splits/test.csv'
        test_file.write_text('IF THIS IS OPENED AS A DATASET, IT MUST FAIL\n')
        before=hashlib.sha256(test_file.read_bytes()).hexdigest()
        output=tmp/'results'
        args=['--seed','42','--rounds','1','--epochs','1','--batch-size','16',
            '--max-clients','2','--min-features','3','--gru-hidden','16',
            '--gru-layers','2','--device','cpu','--torch-threads','1',
            '--data-dir',str(data),'--output-root',str(output)]
        for mode in ['global_budget_cap','native_threshold','full_features']:
            stdout=call(['--mode',mode,*args,'--alpha','.5'])
            r=output/'seed42_1r_1e_balanced'/mode
            assert (r/'RUN_COMPLETE.txt').exists()
            s=json.loads((r/'summary.json').read_text())
            assert s['client_rounds']==2 and s['sequence_length']==1
            assert s['gru_hidden']==16 and s['gru_layers']==2
            assert 0<=s['mean_independent_local_certification_macro_f1']<=1
            csv=pd.read_csv(r/'client_round_metrics.csv')
            assert len(csv)==2 and csv.certification_macro_f1.between(0,1).all()
            if mode=='global_budget_cap': assert int(csv.original_resource_violation.sum())==0
            if mode=='full_features':
                assert list(csv.selected_features)==[39,39]
                assert s['alpha_warmup_calibration_accuracy'] is None
            assert 'SKIP completed' in call(['--mode',mode,*args,'--alpha','.5','--resume'])
            print(f'PASS synthetic {mode}: GRU, budget audit, independent client metrics')
        assert hashlib.sha256(test_file.read_bytes()).hexdigest()==before
        # The code path also supports GRU-based TRAIN/SELECTION alpha calibration.
        call(['--mode','global_budget_cap',*args[:-2], '--output-root',str(tmp/'calibrated')])
        # Mark incomplete, not a five-seed completion.
        r=subprocess.run([sys.executable,str(REPORTER), '--seeds','42','123',
            '--rounds','1','--epochs','1', '--input-root',str(output),
            '--report-root',str(tmp/'report')],capture_output=True,text=True)
        assert r.returncode==0,(r.stdout,r.stderr)
        assert 'INCOMPLETE' in r.stdout
        print('PASS missing-seed reporter and no-heldout-TEST access')
    print('ALL SYNTHETIC GRU TESTS PASSED. No real CICIoT2023 or TEST loaded.')

if __name__=='__main__':test()
