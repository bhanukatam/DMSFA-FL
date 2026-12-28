#!/usr/bin/env python3
"""End-to-end synthetic E5 test; no original project data or held-out TEST loaded."""
import json, shutil, subprocess, sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve()
PROJECT=HERE.parents[3]
V4=PROJECT/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
if not (V4/'dmsfa_core.py').exists():raise SystemExit('Original v4 core missing')
with TemporaryDirectory(prefix='e5_synthetic_') as work:
    root=Path(work)
    c=root/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
    c.parent.mkdir(parents=True);shutil.copytree(V4,c,ignore=shutil.ignore_patterns('__pycache__'))
    scripts=root/'DMSFA_Experiments/Experiment_05/Code';scripts.mkdir(parents=True)
    for f in ['run_e5_controlled_risk.py','aggregate_e5_controlled_risk.py']:
        shutil.copy(HERE.with_name(f),scripts/f)
    data=root/'data/processed';(data/'clients').mkdir(parents=True);(data/'splits').mkdir()
    rng=np.random.default_rng(23);frames=[];cols=[f'feature{j}' for j in range(39)]
    for cid in range(10):
        values=rng.normal(size=(52,39)).astype('float32')
        labels=np.where(values[:,0]+values[:,1]+rng.normal(0,.45,52)>0,'attack','benign')
        df=pd.DataFrame(values,columns=cols);df['Label']=labels
        df.to_csv(data/'clients'/f'client_{cid:02d}.csv',index=False);frames.append(df)
    pooled=pd.concat(frames,ignore_index=True)
    pooled.to_csv(data/'splits/train.csv',index=False)
    pooled.sample(90,random_state=2).to_csv(data/'splits/validation.csv',index=False)
    # A deliberately malformed file. If loaded, it would raise a schema error.
    (data/'splits/test.csv').write_text('POISONED_HELDOUT_DO_NOT_READ\n')
    out=root/'out'
    run=[sys.executable,str(scripts/'run_e5_controlled_risk.py'),
      '--seed','42','--epochs','1','--candidate-trainings','3',
      '--candidate-batch','2','--starting-features','5',
      '--min-features','2','--max-clients','2',
      '--data-dir',str(data),'--output-root',str(out),
      '--device','cpu','--torch-threads','1']
    result=subprocess.run(run,cwd=root,capture_output=True,text=True,timeout=120)
    if result.returncode:
        print(result.stdout,result.stderr)
        raise AssertionError('E5 synthetic runner failed')
    exp=out/'seed42_r1_1e_cand3';assert (exp/'RUN_COMPLETE.txt').exists()
    df=pd.read_csv(exp/'client_risk_metrics.csv')
    assert len(df)==6 and sorted(df.risk.unique().tolist())==[.2,.5,.8]
    assert np.allclose(df.required_quality,[.54,.60,.66]*2)
    assert not df.resource_violation.any()
    assert all(df.groupby('client').budget.nunique()==1)
    assert all(df.groupby('client').full_selection_macro_f1.nunique()==1)
    for _,group in df.groupby('client'):
        assert len(group)==3 and len(set(group.seed))==1
    assert (exp/'E5_risk_vs_feature_count.png').exists()
    assert (exp/'E5_risk_vs_required_quality.png').exists()
    assert (exp/'mask_history.json').exists()
    second=subprocess.run(run+['--resume'],cwd=root,capture_output=True,text=True,timeout=15)
    assert second.returncode==0 and 'SKIP completed' in second.stdout
    agg=subprocess.run([sys.executable,str(scripts/'aggregate_e5_controlled_risk.py'),
       '--output-root',str(out),'--seeds','42','123','456','789','2026',
       '--epochs','1','--candidate-trainings','3'],
       cwd=root,capture_output=True,text=True,timeout=20)
    assert agg.returncode==0,(agg.stdout,agg.stderr)
    assert 'Complete seeds 1/5' in agg.stdout
    print('PASS: three risk levels, equal init and training, disjoint certification, budgets, caching, resume, plots, incomplete-seed aggregator')
    print('PASS: malformed held-out TEST file ignored. NO original project data accessed.')
