#!/usr/bin/env python3
"""Synthetic end-to-end E8 tests; never read original project dataset."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'DMSFA_Experiments/Experiment_08/Code'))
from run_e8_iid_noniid_v4 import fixed_pools,balanced_assign,build_clients,main
from aggregate_e8_iid_noniid_v4 import aggregate


def test():
    with TemporaryDirectory(prefix='e8_synthetic_') as tmp:
        base=Path(tmp);data=base/'data'/'splits';data.mkdir(parents=True)
        rng=np.random.default_rng(98)
        n=520;d=39
        labels=np.array([f'Class_{i%4}' for i in range(n)])
        features=rng.normal(size=(n,d))
        for i in range(4):features[labels==f'Class_{i}',i]+=2.2
        df=pd.DataFrame(features,columns=[f'f{i:02d}' for i in range(d)])
        df['Label']=labels
        df.to_csv(data/'train.csv',index=False)
        val=130
        sample=pd.DataFrame(rng.normal(size=(val,d)),columns=[f'f{i:02d}' for i in range(d)])
        sample['Label']=[f'Class_{i%4}' for i in range(val)]
        sample.to_csv(data/'validation.csv',index=False)
        (data/'test.csv').write_text('BROKEN TEST FILE — must never be parsed\n')
        ys=np.array([i%4 for i in range(n)])
        tr,va=fixed_pools(ys,42)
        assert not np.intersect1d(tr,va).size and len(tr)+len(va)==n
        a,aff=balanced_assign(ys[tr],3,'noniid',1043,alpha=.3)
        b,_=balanced_assign(ys[va],3,'noniid',2045,alpha=.3,existing_weights=aff)
        assert sum(len(v) for v in a)==len(tr) and sum(len(v) for v in b)==len(va)
        assert len(set(np.concatenate(a).tolist()))==len(tr)
        original=pd.read_csv
        def guarded_read_csv(path,*args,**kwargs):
            if Path(path).name=='test.csv':raise AssertionError('E8 ATTEMPTED TO READ THE HELD-OUT TEST FILE')
            return original(path,*args,**kwargs)
        with patch.object(pd,'read_csv',side_effect=guarded_read_csv):
            infos={}
            for regime in ('iid','noniid'):
                _,_,clients,_,_,aud,pool=build_clients(base/'data',42,regime,3,.3,.5)
                infos[regime]=(aud,pool)
                assert len(clients)==3
                assert all(len(c['y_select'])>0 and len(c['y_cert'])>0 for c in clients)
                main(['--regime',regime,'--seed','42','--data-dir',str(base/'data'),
                    '--output-root',str(base/'results'),'--clients','3','--rounds','2','--epochs','1',
                    '--candidate-trainings','2','--device','cpu'])
            assert infos['iid'][1]==infos['noniid'][1]
            for regime in ('iid','noniid'):
                sub=base/'results'/'seed42_2r_1e_cand2_alpha0.3_clients3'/regime
                assert (sub/'RUN_COMPLETE.txt').exists() and not (sub/'RUN_INCOMPLETE.txt').exists()
                assert (sub/'E8_FEDERATED_REPORT.md').exists() and (sub/'final_model.pt').exists()
                assert len(pd.read_csv(sub/'round_metrics.csv'))==2
                assert len(pd.read_csv(sub/'client_round_metrics.csv'))==6
                assert (sub/'E8_quality_by_round.png').exists()
                info=json.loads((sub/'manifest.json').read_text())
                assert info['no_test_access'] is True
                main(['--regime',regime,'--seed','42','--data-dir',str(base/'data'),
                    '--output-root',str(base/'results'),'--clients','3','--rounds','2','--epochs','1',
                    '--candidate-trainings','2','--device','cpu','--resume'])
            n=aggregate(base/'results',2,1,2,.3,3,[42,123],base/'aggregates')
            assert n==1
            agg=(base/'aggregates'/'E8_FIVESEED_REPORT.md').read_text()
            assert 'complete pairs: 1/2' in agg
            assert '123' in agg
            assert pd.read_csv(base/'aggregates'/'E8_paired_seeds.csv').shape[0]==1
        print('PASS E8: controlled IID/nonIID partition row conservation, identical raw pools & scaler',flush=True)
        print('PASS E8: unchanged v4 E12 full selector, actual FL aggregation, certifications, reports, plots, resume and paired aggregator',flush=True)
        print('PASS E8: malformed held-out TEST never parsed; synthetic dataset only',flush=True)

if __name__=='__main__':test()
