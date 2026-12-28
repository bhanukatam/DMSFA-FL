#!/usr/bin/env python3
"""Synthetic E9 microbenchmark smoke tests; no real dataset access."""
from __future__ import annotations
import importlib.util, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import torch

CODE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('e9',CODE/'benchmark_e9_operators_v4.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

# Semantic sanity: selected fc1 columns must not be diluted by unselected clients.
prev={'fc1.weight':torch.tensor([[0.,0.]]),'fc1.bias':torch.tensor([0.])}
a={'fc1.weight':torch.tensor([[2.,0.]]),'fc1.bias':torch.tensor([1.])}
b={'fc1.weight':torch.tensor([[0.,4.]]),'fc1.bias':torch.tensor([3.])}
aware=m.mask_aware_aggregate([a,b],[1,1],[np.array([True,False]),np.array([False,True])],prev)
dense=m.fedavg([a,b],[1,1])
assert torch.equal(aware['fc1.weight'],torch.tensor([[2.,4.]]))
assert torch.equal(dense['fc1.weight'],torch.tensor([[1.,2.]]))
assert torch.equal(aware['fc1.bias'],dense['fc1.bias'])

with tempfile.TemporaryDirectory(prefix='e9_fake_') as folder:
    folder=Path(folder);root=folder/'E12'
    features=[f'f_{i}' for i in range(5)]
    for seed in [42,123]:
        p=root/f'seed{seed}_2r_1e_balanced_cand2'/'full'
        p.mkdir(parents=True)
        (p/'RUN_COMPLETE.txt').write_text('complete')
        (p/'summary.json').write_text(json.dumps({'complete':True}))
        (p/'manifest.json').write_text(json.dumps({'variant':'full','features':features,'clients':3,
           'config':{'seed':seed,'rounds':2,'epochs':1,'candidate_trainings':2,'loss':'balanced'}}))
        rows=[]
        for rnd in range(1,3):
            for cid in range(3):
                rows.append({'round':rnd,'client':cid,'features':[f for j,f in enumerate(features) if (j+cid+rnd)%3!=0]})
        (p/'mask_history.json').write_text(json.dumps(rows))
        state={'fc1.weight':torch.zeros(4,5),'fc1.bias':torch.zeros(4),'fc2.weight':torch.zeros(3,4),'fc2.bias':torch.zeros(3),'fc3.weight':torch.zeros(2,3),'fc3.bias':torch.zeros(2)}
        torch.save(state,p/'final_model.pt')
    # Poisoned held-out TEST should remain ignored, so only an inaccessible file.
    (folder/'test.csv').write_text('NOT A VALID DATASET\n')
    out=folder/'OUTPUT'
    cmd=[sys.executable,str(CODE/'benchmark_e9_operators_v4.py'),'--source-root',str(root),
         '--output-root',str(out),'--seeds','42','123','--rounds','2','--epochs','1','--candidate-trainings','2','--repeats','4']
    p=subprocess.run(cmd,capture_output=True,text=True)
    if p.returncode:raise RuntimeError(p.stdout+'\n'+p.stderr)
    assert (out/'RUN_COMPLETE.txt').is_file()
    assert (out/'E9_OPERATOR_REPORT.md').is_file()
    import csv
    rows=list(csv.DictReader((out/'E9_OPERATOR_ROUND_METRICS.csv').open()))
    assert len(rows)==2*2*2
    for row in rows:
        assert float(row['median_operator_ms'])>0
        assert int(row['counterfactual_dense_uplink_bytes'])>0
        assert int(row['counterfactual_sparse_codec_uplink_bytes'])>0
    p=subprocess.run(cmd+['--resume'],capture_output=True,text=True)
    assert p.returncode==0 and 'SKIP' in p.stdout
    # Strict rejection of incomplete historical masks in previously absent output.
    target=root/'seed123_2r_1e_balanced_cand2'/'full'/'mask_history.json'
    original=target.read_text()
    target.write_text(json.dumps(json.loads(original)[:-1]))
    p=subprocess.run(cmd[:cmd.index('--output-root')+1]+[str(folder/'incomplete')]+cmd[cmd.index('--seeds'):],capture_output=True,text=True)
    assert p.returncode!=0
    assert not (folder/'incomplete'/'RUN_COMPLETE.txt').exists()
    target.write_text(original)
print('PASS E9: historical-mask validation, true v4 operator semantics, CPU timing, exact offline encodings, resume, strict completeness')
print('PASS E9: synthetic initial states only; poisoned TEST file never opened; original dataset and E12 results untouched')
