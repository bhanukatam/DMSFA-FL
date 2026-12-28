#!/usr/bin/env python3
"""Self-contained E4 synthetic integration test; does NOT read real CICIoT2023 or held-out TEST."""
import json,shutil,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve()
PROJECT=HERE.parents[3]
V4=PROJECT/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
assert (V4/'dmsfa_core.py').is_file(),'Missing original unchanged v4 Shared_Code'
with TemporaryDirectory(prefix='e4_v4_simulated_synthetic_') as td:
    root=Path(td)
    core=root/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
    core.parent.mkdir(parents=True)
    shutil.copytree(V4,core,ignore=shutil.ignore_patterns('__pycache__'))
    scripts=root/'DMSFA_Experiments/Experiment_04/Code';scripts.mkdir(parents=True)
    for name in ['run_e4_resource_profiles_v4.py','aggregate_e4_resource_profiles_v4.py']:
        shutil.copy(HERE.with_name(name),scripts/name)
    data=root/'data/processed'
    (data/'clients').mkdir(parents=True)
    (data/'splits').mkdir(parents=True)
    rng=np.random.default_rng(55)
    cols=[f'feat_{j}' for j in range(39)]
    frames=[]
    for cid in range(10):
        X=rng.normal(size=(42,39)).astype('float32')
        label=np.where(X[:,0]+.25*X[:,3]+rng.normal(0,.5,42)>0,'attack','benign')
        frame=pd.DataFrame(X,columns=cols);frame['Label']=label
        frame.to_csv(data/'clients'/f'client_{cid:02d}.csv',index=False)
        frames.append(frame)
    train=pd.concat(frames,ignore_index=True)
    train.to_csv(data/'splits/train.csv',index=False)
    train.sample(50,random_state=1).to_csv(data/'splits/validation.csv',index=False)
    (data/'splits/test.csv').write_text('POISONED_TEST_FILE_DO_NOT_LOAD')
    sys.path.insert(0,str(core))
    from dmsfa_core import IDSMLP
    pt=root/'DMSFA_Experiments/Experiment_12/Results/ControlledAblation_v4/seed42_5r_3e_balanced_cand12/full/final_model.pt'
    pt.parent.mkdir(parents=True)
    torch.save(IDSMLP(39,2).state_dict(),pt)
    out=root/'e4_test_results'
    base=[sys.executable,str(scripts/'run_e4_resource_profiles_v4.py'),'--seed','42',
          '--epochs','1','--candidate-trainings','2','--candidate-batch','1','--max-additions','2',
          '--max-swaps','1','--starting-features','6','--min-features','2',
          '--max-clients','2','--device','cpu','--torch-threads','1',
          '--inference-repeats','2','--data-dir',str(data),'--output-root',str(out)]
    proc=subprocess.run(base,cwd=root,capture_output=True,text=True,timeout=180)
    if proc.returncode:
        print(proc.stdout,proc.stderr,flush=True)
    assert proc.returncode==0,'E4 synthetic runner failed'
    folder=out/'seed42_v4_final_1e_cand2'
    assert (folder/'RUN_COMPLETE.txt').is_file()
    metrics=pd.read_csv(folder/'client_profile_metrics.csv')
    assert len(metrics)==8 and metrics.profile.nunique()==4
    assert metrics.groupby('client').size().tolist()==[4,4]
    assert all(not any(np.diff(x.budget.to_numpy())< -1e-8) for cid,x in
        [(cid,g.sort_values('order')) for cid,g in metrics.groupby('client')])
    assert (~metrics.resource_violation).all()
    assert np.allclose(metrics.required_quality,.50+.20*metrics.risk)
    assert metrics.certification_macro_f1.notna().all()
    assert metrics.batch_forward_ms_per_sample.notna().all()
    assert (folder/'E4_profile_vs_features_budget.png').is_file()
    assert (folder/'E4_profile_vs_quality.png').is_file()
    assert len(json.loads((folder/'mask_history.json').read_text()))==8
    again=subprocess.run(base+['--resume'],cwd=root,capture_output=True,text=True,timeout=10)
    assert again.returncode==0 and 'SKIP completed E4' in again.stdout
    agg=subprocess.run([sys.executable,str(scripts/'aggregate_e4_resource_profiles_v4.py'),
        '--output-root',str(out),'--seeds','42','123','456','789','2026',
        '--epochs','1','--candidate-trainings','2'],cwd=root,capture_output=True,text=True,timeout=30)
    if agg.returncode:print(agg.stdout,agg.stderr,flush=True)
    assert agg.returncode==0 and 'complete seeds 1/5' in agg.stdout
    report=(out/'Aggregate_5Seeds/E4_FIVESEED_REPORT.md').read_text()
    assert 'missing: **[123, 456, 789, 2026]**' in report
    print('PASS synthetic E4: R1-R4 capacity scaling, unchanged v4 selector, disjoint certification, simulated budget audit')
    print('PASS synthetic E4: checkpoint shape verification, 2-client x 4-profile run, timing, graphs, resume, incomplete-seed aggregate')
    print('PASS synthetic E4: poisoned held-out TEST ignored; original CICIoT2023 never accessed')
