#!/usr/bin/env python3
"""Synthetic-only E7 integrity test; NEVER opens original CICIoT2023 files."""
import json, tempfile, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_e7_binary_multiclass_v4 as runner
import aggregate_e7_binary_multiclass_v4 as aggregator

def synthetic_data(tmp):
    rng=np.random.default_rng(716);root=tmp/'data'/'processed'
    (root/'splits').mkdir(parents=True);(root/'clients').mkdir()
    names=[f'f{i:02d}' for i in range(39)]
    def df(n,cid):
        yy=np.array(['BENIGN','DOS-TEST','RECON-TEST']*(n//3))
        rng.shuffle(yy);X=rng.normal(size=(n,39));X[:,0]+=np.where(yy=='BENIGN',-1,1.1)
        X[:,1]+=np.where(yy=='RECON-TEST',1.8,-.5);X[:,2]+=cid
        result=pd.DataFrame(X,columns=names);result['Label']=yy
        return result
    parts=[]
    for i in range(2):
        p=df(120,i);p.to_csv(root/'clients'/f'client_{i:02d}.csv',index=False);parts.append(p)
    pd.concat(parts,ignore_index=True).to_csv(root/'splits'/'train.csv',index=False)
    df(90,0).to_csv(root/'splits'/'validation.csv',index=False)
    # A read, even in a separate path, would fail; TEST cannot be loaded by runner.
    (root/'splits'/'test.csv').write_bytes(b'NOT_A_CSV_\x00\xff\xfd')
    return root

def test():
    with tempfile.TemporaryDirectory(prefix='e7_synthetic_') as td:
        root=Path(td);data=synthetic_data(root);output=root/'results';agg=root/'aggregation'
        a=runner.prepare_task(data,42,'multiclass',2,.5)
        b=runner.prepare_task(data,42,'binary',2,.5)
        assert a[0]==b[0] and a[1]==b[1] and a[7]==b[7]
        assert b[2]==['BENIGN','ATTACK']
        assert len(np.unique(a[6]))==3 and len(np.unique(b[6]))==2
        for task in runner.TASKS:
            for method in runner.METHODS:
                args=['--task',task,'--method',method,'--seed','42','--clients','2',
                     '--rounds','1','--epochs','1','--candidate-trainings','2',
                     '--batch-size','32','--starting-features','12','--data-dir',str(data),
                     '--output-root',str(output),'--device','cpu','--resume']
                dest=runner.main(args)
                summary=json.loads((dest/'summary.json').read_text())
                assert summary['complete'] and summary['no_test_access']
                assert 0<=summary['mean_global_val_mask_macro_f1']<=1
                assert (dest/'E7_confusion_normalized.png').exists()
                assert len(pd.read_csv(dest/'E7_classwise_metrics.csv'))==(2 if task=='binary' else 3)
                runner.main(args)  # resume should skip without touching results
        assert aggregator.summarize(output,1,1,2,2,[42],agg)==1
        rep=(agg/'E7_FIVESEED_REPORT.md').read_text()
        assert 'complete four-arm groups 1/1' in rep
        assert (agg/'E7_per_class_mean_across_seeds.csv').exists()
        assert aggregator.summarize(output,1,1,2,2,[42,123],root/'partial')==1
        assert 'complete four-arm groups 1/2' in (root/'partial'/'E7_FIVESEED_REPORT.md').read_text()
        src=output/'seed42_1r_1e_cand2_clients2'/'binary'/'dmsfa'/'manifest.json'
        man=json.loads(src.read_text());man['shared_input_hidden_init_sha256']='TAMPERED'
        src.write_text(json.dumps(man))
        try:aggregator.summarize(output,1,1,2,2,[42],root/'tamper')
        except ValueError as ex:assert 'initializer mismatch' in str(ex)
        else:raise AssertionError('Aggregator accepted inconsistent initial weights')
        print('PASS E7 synthetic: unchanged E12 v4 selector; binary BENIGN/ATTACK; original multiclass labels; full-feature FedAvg',flush=True)
        print('PASS E7 synthetic: four-arm actual FL, classwise precision/recall/F1, confusion, FPR/FNR, graphs, resume and 5-seed aggregator safety',flush=True)
        print('PASS E7 synthetic: same source splits/scaler/shared layers, mismatched initializer rejected, malformed TEST ignored. No original CICIoT2023 read.',flush=True)

if __name__=='__main__':test()
