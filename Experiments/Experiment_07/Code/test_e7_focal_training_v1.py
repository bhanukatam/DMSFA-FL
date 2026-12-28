#!/usr/bin/env python3
"""Synthetic E7 focal vs balanced integrity test; never opens project data."""
from pathlib import Path
import tempfile,sys,json
import torch
import torch.nn.functional as F
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_e7_binary_multiclass_v4 import synthetic_data
import e7_focal_training_pilot_v1 as focal
import summarize_e7_focal_pilot_v1 as aggregate

def main():
    torch.set_num_threads(2)
    logits=torch.tensor([[1.2,-1.0,.4],[-.6,1.4,.2],[.9,1.1,-.2]],dtype=torch.float32,requires_grad=True)
    labels=torch.tensor([0,1,1]);weights=torch.tensor([1.2,.75,2.0])
    a=focal.TrainOnlyFocal(weights,0)(logits,labels)
    b=F.cross_entropy(logits,labels,weight=weights)
    assert torch.allclose(a,b,rtol=1e-6,atol=1e-7),f'{a} != {b}'
    assert torch.isfinite(focal.TrainOnlyFocal(weights,2)(logits,labels))
    with tempfile.TemporaryDirectory(prefix='e7_focal_integrity_') as t:
        root=Path(t);data=synthetic_data(root)
        out=root/'focal'
        for loss in ['balanced','focal']:
            for method in ['dmsfa','full_fedavg']:
                args=[ '--loss',loss,'--method',method,'--seed','42','--rounds','1','--epochs','1',
                       '--candidate-trainings','2','--clients','2','--data-dir',str(data),
                       '--output-root',str(out),'--device','cpu','--resume']
                dest=focal.main(args)
                s=json.loads((dest/'summary.json').read_text())
                assert s['complete'] and s['no_test_access']
                assert 0<=s['mean_global_val_mask_macro_f1']<=1
                assert json.loads((dest/'manifest.json').read_text())['config']['loss']==loss
                assert dest == focal.main(args)
        val=aggregate.aggregate(out,42,1,1,2,2)
        assert len(val)==4
        # Current implementation does not overwrite original E7 result tree.
        assert not (root/'DMSFA_Experiments/Experiment_07/Results/BinaryMulticlass_v4').exists()
        # Fail closed if a provenance signature is tampered with.
        path=out/'focal'/'seed42_1r_1e_cand2_clients2'/'multiclass'/'dmsfa'/'FOCAL_PILOT_PROVENANCE.json'
        prior=json.loads(path.read_text());prior['enhancement_sha256']='changed';path.write_text(json.dumps(prior))
        try:focal.main(['--loss','focal','--method','dmsfa','--seed','42','--rounds','1','--epochs','1','--candidate-trainings','2','--clients','2','--data-dir',str(data),'--output-root',str(out),'--device','cpu','--resume'])
        except ValueError as e:assert 'provenance' in str(e)
        else:raise AssertionError('Tampered provenance accepted')
    print('PASS E7 focal pilot synthetic: gamma0 equals balanced CE, full 2×2 paired training, proper resume guards, TEST poison never accessed, original results untouched.',flush=True)

if __name__=='__main__':main()
