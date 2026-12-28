#!/usr/bin/env python3
"""Synthetic E6 integration tests. No original CICIoT2023 or held-out TEST read."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,subprocess,sys
import numpy as np
import pandas as pd

CODE=Path(__file__).resolve().parent
ARMS=('dynamic_control','dynamic_shock','static_control','static_shock')


def call(cmd,cwd):
    run=subprocess.run(cmd,cwd=cwd,text=True,capture_output=True,timeout=120)
    if run.returncode:
        print('COMMAND:',cmd,'\nSTDOUT:',run.stdout,'\nSTDERR:',run.stderr)
        raise AssertionError('Test command failed')
    return run.stdout

with TemporaryDirectory(prefix='e6shock_synthetic_') as td:
    td=Path(td)
    data=td/'data/processed';(data/'clients').mkdir(parents=True);(data/'splits').mkdir(parents=True)
    rng=np.random.default_rng(2026);frames=[]
    for cid in range(10):
        x=rng.normal(size=(44,39)).astype('float32')
        y=np.where(x[:,0]+x[:,1]+rng.normal(scale=.4,size=len(x))>0,'attack','benign')
        f=pd.DataFrame(x,columns=[f'x{j}' for j in range(39)]);f['Label']=y
        f.to_csv(data/'clients'/f'client_{cid:02d}.csv',index=False);frames.append(f)
    pool=pd.concat(frames,ignore_index=True)
    pool.to_csv(data/'splits/train.csv',index=False)
    pool.sample(70,random_state=21).to_csv(data/'splits/validation.csv',index=False)
    (data/'splits/test.csv').write_text('POISONED MALFORMED HELD-OUT TEST, DO NOT READ\n"invalid\n')
    output=td/'out';report=td/'aggregate'
    for arm in ARMS:
        cmd=[sys.executable,str(CODE/'run_e6_shock_v4.py'),'--arm',arm,
            '--seed','42','--rounds','3','--epochs','1','--candidate-trainings','3',
            '--candidate-batch','2','--starting-features','5','--min-features','2',
            '--max-clients','2','--data-dir',str(data),'--output-root',str(output),
            '--device','cpu','--torch-threads','1','--resume']
        stdout=call(cmd,td)
        assert 'E6 '+arm+' COMPLETE' in stdout
        again=call(cmd,td)
        assert 'SKIP completed E6' in again
        v='full' if arm.startswith('dynamic') else 'no_dynamic'
        path=output/'shock_r2to2_f55'/arm/'seed42_3r_1e_balanced_cand3'/v
        assert (path/'RUN_COMPLETE.txt').exists()
        doc=json.loads((path/'manifest.json').read_text())
        assert doc['E6_controlled_study']['arm']==arm
        rows=pd.read_csv(path/'client_round_metrics.csv')
        assert len(rows)==6 and not rows.original_budget_violation.any(),arm
        if arm.startswith('static'):
            masks=json.loads((path/'mask_history.json').read_text())
            for cid in range(2):
                assert len({tuple(item['features']) for item in masks if item['client']==cid})==1
    # The resource intervention must actually affect the saved budget values,
    # while all pre-shock and recovery round budgets stay matched.
    def loaded_client(arm):
        v='full' if arm.startswith('dynamic') else 'no_dynamic'
        path=output/'shock_r2to2_f55'/arm/'seed42_3r_1e_balanced_cand3'/v
        return pd.read_csv(path/'client_round_metrics.csv').sort_values(['round','client']).reset_index(drop=True)
    control=loaded_client('dynamic_control')
    shock=loaded_client('dynamic_shock')
    for rnd in (1,3):
        a=control[control['round']==rnd].original_resource_budget.to_numpy()
        b=shock[shock['round']==rnd].original_resource_budget.to_numpy()
        assert np.allclose(a,b),f'Matched budget mismatch at round {rnd}'
    a=control[control['round']==2].original_resource_budget.to_numpy()
    b=shock[shock['round']==2].original_resource_budget.to_numpy()
    assert np.allclose(b,a*.55), 'Shock resource budget not scaled by 0.55'
    static_a=loaded_client('static_control')
    static_b=loaded_client('static_shock')
    assert np.allclose(static_a.selector_resource_budget,static_b.selector_resource_budget), 'Static known-horizon budgets must match'
    aggregate_cmd=[sys.executable,str(CODE/'aggregate_e6_shock_v4.py'),
        '--output-root',str(output),'--report-dir',str(report),'--seeds','42',
        '--rounds','3','--epochs','1','--candidate-trainings','3']
    out=call(aggregate_cmd,td)
    assert 'groups 1/1' in out and 'pre-shock mask differences=0' in out
    assert (report/'E6_SHOCK_REPORT.md').exists()
    assert (report/'E6_resource_shock_quality.png').exists()
    assert (report/'E6_resource_shock_features.png').exists()
    assert len(pd.read_csv(report/'E6_shock_vs_control.csv'))==12
    incomplete=subprocess.run(aggregate_cmd[:-6]+['--seeds','42','123','--rounds','3','--epochs','1','--candidate-trainings','3'],cwd=td,text=True,capture_output=True,timeout=30)
    assert incomplete.returncode!=0,'Incomplete multi-seed aggregation should be rejected'
print('PASS E6 synthetic: four matched FL arms; resource interventions, frozen static masks, independent certification, aggregation, figures, strict completeness')
print('PASS E6 synthetic: poisoned held-out TEST never read; original CICIoT2023 never accessed')
