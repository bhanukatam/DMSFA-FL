#!/usr/bin/env python3
"""Synthetic-only E12 test; never reads user project data or held-out test."""
import json, shutil, subprocess, sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd

SOURCE=Path(__file__).resolve()
PROJECT=SOURCE.parents[3]
V4=PROJECT/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
if not V4.exists():raise SystemExit('Need installed v4 resource-fair runner first')
VARIANTS=['full','no_resource','no_risk','no_dynamic','no_mask_aware','no_cost_preference']

with TemporaryDirectory(prefix='e12_synthetic_') as root:
    root=Path(root)
    core=root/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
    core.parent.mkdir(parents=True,exist_ok=True)
    shutil.copytree(V4,core,ignore=shutil.ignore_patterns('__pycache__'))
    code=root/'DMSFA_Experiments/Experiment_12/Code'
    code.mkdir(parents=True,exist_ok=True)
    shutil.copy(SOURCE,code/SOURCE.name)
    for fn in ['run_e12_ablation.py','aggregate_e12.py']:
        shutil.copy(SOURCE.with_name(fn),code/fn)
    data=root/'data/processed'
    (data/'clients').mkdir(parents=True)
    (data/'splits').mkdir()
    rng=np.random.default_rng(2026)
    frames=[]; cols=[f'x{j}' for j in range(39)]
    for cid in range(10):
        vals=rng.normal(size=(44,39)).astype('float32')
        labels=np.where(vals[:,0]+vals[:,1]+rng.normal(scale=.4,size=len(vals))>0,'attack','benign')
        f=pd.DataFrame(vals,columns=cols);f['Label']=labels
        f.to_csv(data/'clients'/f'client_{cid:02d}.csv',index=False)
        frames.append(f)
    pooled=pd.concat(frames,ignore_index=True)
    pooled.to_csv(data/'splits/train.csv',index=False)
    pooled.sample(70,random_state=21).to_csv(data/'splits/validation.csv',index=False)
    out=root/'outputs'
    for v in VARIANTS:
        cmd=[sys.executable,str(code/'run_e12_ablation.py'),
          '--variant',v,'--seed','42','--rounds','2','--epochs','1',
          '--candidate-trainings','3','--candidate-batch','2',
          '--min-features','2','--starting-features','5',
          '--max-clients','2','--data-dir',str(data),
          '--output-root',str(out),'--device','cpu','--torch-threads','1']
        result=subprocess.run(cmd,cwd=root,text=True,capture_output=True,timeout=120)
        if result.returncode:
            print(result.stdout,result.stderr)
            raise AssertionError(f'Variant failed: {v}')
        run=out/'seed42_2r_1e_balanced_cand3'/v
        assert (run/'RUN_COMPLETE.txt').exists(),v
        record=json.loads((run/'summary.json').read_text())
        assert record['round']==2 and record['active_clients']==2
        assert 0<=record['mean_independent_local_certification_macro_f1']<=1
        client=pd.read_csv(run/'client_round_metrics.csv')
        if v!='no_resource':
            assert not client.original_budget_violation.any(),v
        assert len(client)==4
        if v=='no_dynamic':
            history=json.loads((run/'mask_history.json').read_text())
            for cid in range(2):
                a=[r['features'] for r in history if r['client']==cid]
                assert a[0]==a[1], 'Static mask changed'
        if v=='no_risk':
            assert (client.selector_risk==.5).all(), 'Risk signal not neutralized'
        print('PASS:',v)
    result=subprocess.run([sys.executable,str(code/'aggregate_e12.py'),
              '--output-root',str(out),'--rounds','2','--epochs','1',
              '--candidate-trainings','3','--seeds','42'],
              cwd=root,text=True,capture_output=True,timeout=30)
    if result.returncode:
        print(result.stdout,result.stderr)
        raise AssertionError('Aggregator failed')
    assert 'Completed: 6/6' in result.stdout,result.stdout
    print('PASS: six synthetic paired v4 ablation variants; independent client certification, resource violations, static masks, aggregate report')
    print('NO CICIoT2023 PROJECT DATA / NO HELD-OUT TEST DATA ACCESSED')
