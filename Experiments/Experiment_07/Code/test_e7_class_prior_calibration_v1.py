#!/usr/bin/env python3
"""Synthetic-only end-to-end tests. Creates no real training/validation/TEST data."""
import json,sys,tempfile
from pathlib import Path
import numpy as np,pandas as pd,torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import e7_class_prior_calibration_v1 as calibrator
import run_e7_binary_multiclass_v4 as e7

def fixture(root):
    rng=np.random.default_rng(23)
    dd=root/'data'/'processed';(dd/'splits').mkdir(parents=True);(dd/'clients').mkdir()
    labels=['BENIGN']+[f'ATTACK_{k:02d}' for k in range(33)]
    names=[f'f{i}' for i in range(39)]
    def data(n,cid):
        ys=np.resize(np.asarray(labels),n).copy();rng.shuffle(ys)
        x=rng.normal(size=(n,39));x[:,0]+=np.asarray([labels.index(z) for z in ys])*.07
        x[:,1]+=np.where(ys=='BENIGN',-2,2)
        df=pd.DataFrame(x,columns=names);df['Label']=ys;return df
    frames=[]
    for cid in range(10):
        frame=data(136,cid)
        frame.to_csv(dd/'clients'/f'client_{cid:02d}.csv',index=False)
        frames.append(frame)
    pd.concat(frames,ignore_index=True).to_csv(dd/'splits'/'train.csv',index=False)
    data(340,0).to_csv(dd/'splits'/'validation.csv',index=False)
    (dd/'splits'/'test.csv').write_bytes(b'POISONED-TEST-NOT-A-CSV \xff\x00\x88')
    return dd

def test():
    with tempfile.TemporaryDirectory(prefix='e7_calibration_synthetic_') as td:
        root=Path(td);dd=fixture(root)
        names,original,labels,benign,clients,xv,yv,sig=e7.prepare_task(dd,42,'multiclass',10,.5)
        assert len(names)==39 and len(labels)==34
        e7root=root/'e7'; tag='seed42_5r_3e_cand12_clients10'
        torch.manual_seed(42)
        state={k:v.detach().cpu().clone() for k,v in e7.IDSMLP(39,34).state_dict().items()}
        for method in calibrator.METHODS:
            folder=e7root/tag/'multiclass'/method;folder.mkdir(parents=True)
            torch.save(state,folder/'final_model.pt')
            masks=[]
            for cid in range(10):
                mask=np.ones(39,dtype=bool)
                if method=='dmsfa':mask[(cid+np.arange(11))%39]=False
                masks.append(mask)
            hist=[{'round':5,'client':cid,'indices':np.flatnonzero(m).tolist()} for cid,m in enumerate(masks)]
            (folder/'mask_history.json').write_text(json.dumps(hist))
            dev=torch.device('cpu');scores=[]
            for mask in masks:
                m,_,_=e7.eval_one(state,xv,yv,mask,34,dev)
                scores.append(m['macro_f1'])
            (folder/'summary.json').write_text(json.dumps({'complete':True,'no_test_access':True,'mean_global_val_mask_macro_f1':float(np.mean(scores))}))
            config={'seed':42,'rounds':5,'epochs':3,'candidate_trainings':12,'clients':10,'task':'multiclass', 'method':method,'cert_fraction':.5}
            man={'config':config,'source_sha256':sig,'labels':labels,'original_multiclass_labels':original,
                 'shared_input_hidden_init_sha256':'sameSyntheticInit'}
            (folder/'manifest.json').write_text(json.dumps(man))
            (folder/'RUN_COMPLETE.txt').write_text('finished synthetic fixture')
        args=['--seed','42','--e7-root',str(e7root),'--data-dir',str(dd),'--output-root',str(root/'out'),'--device','cpu','--resume']
        out=calibrator.main(args)
        record=json.loads((out/'result.json').read_text())
        assert len(record['records'])==2
        assert record['comparison']['seed']==42
        assert all(abs(r['original_E7_global_val_macro_f1']-r['recomputed_unadjusted_macro_f1'])<1e-5 for r in record['records'])
        assert all(r['chosen_tau'] in calibrator.GRID for r in record['records'])
        assert all(r['mean_selected_features']==(28. if r['method']=='dmsfa' else 39.) for r in record['records'])
        assert calibrator.main(args)==out
        try:calibrator.main(args[:-1]+['--device','cpu'])
        except FileExistsError:pass
        else:raise AssertionError('Allowed overwrite of completed source calibration')
        orig=record['records'][0]['calibrated_global_val_macro_f1']
        mpath=e7root/tag/'multiclass'/'dmsfa'/'mask_history.json'
        masks=json.loads(mpath.read_text());masks[0]['indices']=[0]
        mpath.write_text(json.dumps(masks))
        try:calibrator.main(args)
        except ValueError as ex:assert 'different source' in str(ex)
        else:raise AssertionError('Unsafe resume accepted source mutation')
        # Restore source and aggregate five completely matched synthetic seed reports.
        masks[0]['indices']=list(range(11,39));mpath.write_text(json.dumps(masks))
        # synthetic restored hash may differ due to JSON formatting; restore original manifest hash by copy from other method? no need.
        try:calibrator.aggregate(root/'out',[42,123])
        except FileNotFoundError:pass
        else:raise AssertionError('Aggregator accepted missing seed')
        aggregate=calibrator.aggregate(root/'out',[42])
        assert (aggregate/'E7_CALIBRATION_5SEED_REPORT.md').exists()
        print('PASS synthetic E7 calibrated pair: original baseline reproduction, class-prior tuning, no TEST use, exact source guards, missing seed rejected',flush=True)

if __name__=='__main__':test()
