#!/usr/bin/env python3
"""Synthetic-only reproducibility and end-to-end tests for same-protocol runner."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd

RUNNER=Path(__file__).with_name('run_fedfere_sameprotocol.py')
AGGREGATOR=Path(__file__).with_name('aggregate_fedfere_sameprotocol.py')

def go(args):
    r=subprocess.run([sys.executable,str(RUNNER),*args],text=True,capture_output=True,timeout=180)
    if r.returncode:
        print(r.stdout);print(r.stderr)
        raise AssertionError(f'Runner failed with exit={r.returncode}')
    return r.stdout


def test():
    with TemporaryDirectory(prefix='fedfere_sameprotocol_synthetic_') as t:
        t=Path(t)
        data=t/'data'/'processed';(data/'clients').mkdir(parents=True)
        (data/'splits').mkdir(parents=True)
        rng=np.random.default_rng(42)
        cols=[f'f{j}' for j in range(39)]
        dfs=[]
        for cid in range(10):
            labels=np.tile(np.array(['a','b','c']),28)
            rng.shuffle(labels)
            vals=rng.normal(size=(len(labels),39))
            vals[:,0]+=np.where(labels=='a',.6,0.)
            df=pd.DataFrame(vals,columns=cols);df['Label']=labels
            df.to_csv(data/'clients'/f'client_{cid:02d}.csv',index=False)
            dfs.append(df)
        train=pd.concat(dfs,ignore_index=True)
        train.to_csv(data/'splits/train.csv',index=False)
        train.sample(55,random_state=9).to_csv(data/'splits/validation.csv',index=False)
        testfile=data/'splits/test.csv'
        testfile.write_text('THIS FILE IS INTENTIONALLY INVALID AND MUST NEVER BE TOUCHED\n')
        before=hashlib.sha256(testfile.read_bytes()).digest()
        ref=t/'reference'/'seed42_1r_1e_balanced_cand12'/'full'
        ref.mkdir(parents=True)
        (ref/'RUN_COMPLETE.txt').write_text('synthetic fixture\n')
        (ref/'manifest.json').write_text(json.dumps({'features':cols,
            'config':{'seed':42,'rounds':1,'epochs':1,'batch_size':16,'learning_rate':.001,
                      'loss':'balanced','cert_fraction':.5,'max_clients':None,'max_features':39}}))
        target_counts={cid:20+cid%4 for cid in range(10)}
        (ref/'mask_history.json').write_text(json.dumps([{'round':1,'client':cid,
            'features':cols[:target_counts[cid]]} for cid in range(10)]))
        (ref/'summary.json').write_text(json.dumps({'mean_independent_local_certification_macro_f1':.4,
            'worst_client_certification_macro_f1':.3,'mean_client_features':21.3,
            'all_round_resource_violations':0}))
        output=t/'results'
        base=['--seed','42','--rounds','1','--epochs','1','--batch-size','16',
              '--min-features','3','--max-features','39','--device','cpu',
              '--torch-threads','1','--data-dir',str(data),
              '--output-root',str(output),'--reference-root',str(t/'reference')]
        for mode in ['native_threshold','global_budget_cap','chi2_count_matched']:
            go(['--mode',mode,*base,'--alpha','.5'])
            folder=output/'seed42_1r_1e_balanced'/mode
            assert (folder/'RUN_COMPLETE.txt').exists()
            summary=json.loads((folder/'summary.json').read_text())
            assert summary['client_rounds']==10
            rows=pd.read_csv(folder/'client_round_metrics.csv')
            assert len(rows)==10 and rows.certification_macro_f1.between(0,1).all()
            if mode!='native_threshold':assert rows.original_resource_violation.sum()==0
            if mode=='chi2_count_matched':
                assert all(int(rows.iloc[cid].selected_features)==target_counts[cid] for cid in range(10))
            print(f'PASS synthetic {mode}: local F1={summary["mean_independent_local_certification_macro_f1"]:.4f}',flush=True)
            assert 'SKIP' in go(['--mode',mode,*base,'--alpha','.5','--resume'])
        assert before==hashlib.sha256(testfile.read_bytes()).digest()
        # Check default warmup alpha path separately on reduced clients.
        warmup=t/'warmup'
        s=go(['--mode','global_budget_cap',*base[:-4],
              '--output-root',str(warmup),'--reference-root',str(t/'reference'),
              '--max-clients','2'])
        assert 'full-feature TRAIN warmup' in s
        print('PASS synthetic alpha warmup/calibration and no-heldout-TEST access',flush=True)
        # Ensure aggregation handles missing-seed rows and emits explicit missing list.
        report=t/'reports'
        p=subprocess.run([sys.executable,str(AGGREGATOR),'--seeds','42','123',
           '--rounds','1','--epochs','1','--output-root',str(output),
           '--reference-root',str(t/'reference'),'--report-root',str(report)],
           text=True,capture_output=True,timeout=60)
        if p.returncode:print(p.stdout,p.stderr);raise AssertionError('Aggregate failed')
        assert 'INCOMPLETE' in p.stdout
        assert (report/'paired_summary.csv').is_file()
        print('PASS aggregation/missing-seed audit',flush=True)
    print('ALL SYNTHETIC TESTS PASSED. No real CICIoT2023 data or TEST accessed.')

if __name__=='__main__':test()
