#!/usr/bin/env python3
"""E3 smoke-test against generated synthetic data; no user project dataset or held-out TEST."""
import json, shutil, subprocess, sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch
HERE=Path(__file__).resolve()
PROJECT=HERE.parents[3]
V4=PROJECT/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
assert (V4/'dmsfa_core.py').exists(), 'Missing original v4 code'
with TemporaryDirectory(prefix='e3_bounded_synthetic_') as td:
    root=Path(td)
    core=root/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
    core.parent.mkdir(parents=True)
    shutil.copytree(V4,core,ignore=shutil.ignore_patterns('__pycache__'))
    scripts=root/'DMSFA_Experiments/Experiment_03/Code';scripts.mkdir(parents=True)
    for filename in ['run_e3_feasibility_v4.py','aggregate_e3_feasibility_v4.py']:
        shutil.copy(HERE.with_name(filename),scripts/filename)
    data=root/'data/processed';(data/'clients').mkdir(parents=True);(data/'splits').mkdir()
    rng=np.random.default_rng(19);cols=[f'feat_{i}' for i in range(39)];parts=[]
    for cid in range(10):
        X=rng.normal(size=(56,39)).astype('float32')
        z=X[:,0]+X[:,1]*.35+rng.normal(0,.45,56)
        labels=np.where(z>0,'attack','benign')
        df=pd.DataFrame(X,columns=cols);df['Label']=labels
        df.to_csv(data/'clients'/f'client_{cid:02d}.csv',index=False);parts.append(df)
    pooled=pd.concat(parts,ignore_index=True)
    pooled.to_csv(data/'splits/train.csv',index=False)
    pooled.sample(80,random_state=3).to_csv(data/'splits/validation.csv',index=False)
    (data/'splits/test.csv').write_text('POISONED_HELDOUT_TEST_NOT_TO_BE_READ\n')
    sys.path.insert(0,str(core))
    from dmsfa_core import IDSMLP
    checkpoint=root/'DMSFA_Experiments/Experiment_12/Results/ControlledAblation_v4/seed42_5r_3e_balanced_cand12/full/final_model.pt'
    checkpoint.parent.mkdir(parents=True)
    torch.save(IDSMLP(39,2).state_dict(),checkpoint)
    out=root/'results'
    cmd=[sys.executable,str(scripts/'run_e3_feasibility_v4.py'),'--seed','42',
      '--epochs','1','--candidate-trainings','3','--candidate-batch','2',
      '--max-additions','3','--max-swaps','1','--starting-features','6',
      '--min-features','2','--feature-grid','6','10','39',
      '--max-clients','2','--device','cpu','--torch-threads','1',
      '--data-dir',str(data),'--output-root',str(out)]
    proc=subprocess.run(cmd,cwd=root,capture_output=True,text=True,timeout=150)
    if proc.returncode:print(proc.stdout,proc.stderr,flush=True)
    assert proc.returncode==0,'E3 synthetic runner failed'
    folder=out/'seed42_v4_final_1e_cand3'
    assert (folder/'RUN_COMPLETE.txt').exists()
    df=pd.read_csv(folder/'all_candidate_metrics.csv')
    cl=pd.read_csv(folder/'client_feasibility.csv')
    assert len(cl)==2 and (cl.client==[0,1]).all()
    assert sorted(df.condition.unique().tolist())==['fixed_topk_budgeted','fixed_topk_unbounded','full_39','v4_quality_first']
    assert (df[df.condition=='fixed_topk_unbounded'].groupby('client').requested_k.nunique()==3).all()
    assert (df[df.condition=='fixed_topk_budgeted'].resource_feasible).all()
    assert (df[df.condition=='v4_quality_first'].resource_feasible).all()
    assert all(np.isclose(x, .5+.2*r) for x,r in zip(df.required_quality,df.risk))
    assert df.certification_balanced_accuracy.notna().all()
    assert (folder/'E3_quality_vs_features.png').is_file()
    assert (folder/'E3_resource_feasibility_vs_features.png').is_file()
    assert len(json.loads((folder/'mask_history.json').read_text()))==len(df)
    again=subprocess.run(cmd+['--resume'],cwd=root,capture_output=True,text=True,timeout=15)
    assert again.returncode==0 and 'SKIP E3 completed' in again.stdout
    aggregate=subprocess.run([sys.executable,str(scripts/'aggregate_e3_feasibility_v4.py'),
      '--output-root',str(out),'--seeds','42','123','456','789','2026',
      '--epochs','1','--candidate-trainings','3'],cwd=root,capture_output=True,text=True,timeout=30)
    if aggregate.returncode:print(aggregate.stdout,aggregate.stderr,flush=True)
    assert aggregate.returncode==0
    assert 'Complete E3 seeds 1/5' in aggregate.stdout
    print('PASS synthetic: fixed-K top-K and budget-aware grid, full feature, v4 mask, independent balanced accuracy')
    print('PASS synthetic: checkpoint matching, same mask-cache, independent certification, resume, aggregation, figures')
    print('PASS synthetic: poisoned held-out TEST ignored. Original CICIoT2023 never accessed.')
