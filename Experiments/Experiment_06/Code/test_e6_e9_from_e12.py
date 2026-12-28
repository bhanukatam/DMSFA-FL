#!/usr/bin/env python3
"""Synthetic read-only E6/E9 consolidation regression test. No original data used."""
from __future__ import annotations
import json, os, subprocess, sys, tempfile
from pathlib import Path
import pandas as pd
CODE=Path(__file__).resolve().parent
SCRIPT=CODE/'aggregate_e6_e9_from_e12.py'

def fake_arm(root,seed,variant):
    out=root/'DMSFA_Experiments/Experiment_12/Results/ControlledAblation_v4'/f'seed{seed}_3r_1e_balanced_cand2'/variant
    out.mkdir(parents=True)
    baseline={'full':.44,'no_dynamic':.42,'no_mask_aware':.439}[variant]
    manifest={'variant':variant,'config':{'seed':seed,'rounds':3,'epochs':1,'candidate_trainings':2,'loss':'balanced',
                    'variant':variant,'output_root':'shared', 'device':'cpu'},'clients':2,'features':['f0','f1','f2'],
              'label_names':['BENIGN','ATTACK'],'model_architecture':[3,64,32,2],
              'data':'TRAIN and validation only; TEST is not read',
              'split':'client-local selection and independent certification; both derived from local validation'}
    (out/'manifest.json').write_text(json.dumps(manifest))
    rounds=[]; masks=[]
    for r in range(1,4):
        feats={ 'full':{1:['f0','f1'],2:['f0','f2'],3:['f1','f2']},
                'no_dynamic':{1:['f0','f1'],2:['f0','f1'],3:['f0','f1']},
                'no_mask_aware':{1:['f0','f1'],2:['f0','f1'],3:['f0','f2']} }[variant][r]
        for c in (0,1):masks.append({'variant':variant,'round':r,'client':c,'features':feats})
        rounds.append({'variant':variant,'seed':seed,'round':r,
                       'mean_independent_local_certification_macro_f1':baseline+.01*r+.001*seed,
                       'global_union_macro_f1':baseline+.02*r,'mean_client_features':2.0,
                       'original_resource_violations':0,'original_quality_successes':0,
                       'mean_selection_time_seconds':.2 if variant!='no_dynamic' or r==1 else 0,
                       'active_clients':2})
    pd.DataFrame(rounds).to_csv(out/'round_metrics.csv',index=False)
    (out/'mask_history.json').write_text(json.dumps(masks))
    summary={**rounds[-1],'complete':True,'all_round_quality_successes':0,'all_round_resource_violations':0,
             'method_wall_seconds':12.0 if variant=='full' else 4.0}
    (out/'summary.json').write_text(json.dumps(summary))
    (out/'RUN_COMPLETE.txt').write_text('Completed validation only')
    return out

def main():
    with tempfile.TemporaryDirectory(prefix='e69_synth_') as temp:
        root=Path(temp)
        poison=root/'data/processed/test.csv'
        poison.parent.mkdir(parents=True)
        poison.write_bytes(b'\xff\xff\xfe\x00poison test unreadable')
        for seed in (1,2):
            for variant in ('full','no_dynamic','no_mask_aware'):fake_arm(root,seed,variant)
        args=[sys.executable,str(SCRIPT),'--project',str(root),'--seeds','1','2','--rounds','3','--epochs','1','--candidate-trainings','2','--strict']
        result=subprocess.run(args,text=True,capture_output=True)
        if result.returncode:raise AssertionError(result.stdout+'\n'+result.stderr)
        e6=root/'DMSFA_Experiments/Experiment_06/Reports/E12_v4_Supporting'
        e9=root/'DMSFA_Experiments/Experiment_09/Reports/E12_v4_Supporting'
        a=pd.read_csv(e6/'E6_mask_transitions.csv');f=pd.read_csv(e9/'E9_final_seed_metrics.csv')
        assert int(a[a.variant=='full'].changed.sum())==8, a
        assert int(a[a.variant=='no_dynamic'].changed.sum())==0,a
        assert len(f)==4 and 'E9' in (e9/'E9_SUPPORTING_REPORT.md').read_text()
        assert (e6/'E6_macro_f1_by_round.png').is_file()
        assert (e9/'E9_cert_macro_f1_by_round.png').is_file()
        partial=subprocess.run([*args[:-1],'--seeds','1','2','3','--strict'],text=True,capture_output=True)
        # Args includes --strict last; overriding seeds repeats harmless, last wins.
        assert partial.returncode != 0, (partial.stdout,partial.stderr)
        assert poison.read_bytes()==b'\xff\xff\xfe\x00poison test unreadable'
        assert all((root/'DMSFA_Experiments/Experiment_12/Results/ControlledAblation_v4'/f'seed{seed}_3r_1e_balanced_cand2'/v/'RUN_COMPLETE.txt').is_file() for seed in (1,2) for v in ('full','no_dynamic','no_mask_aware'))
    print('PASS E6/E9 synthetic: source E12 validation, full/fixed mask transitions, round curves, matched pairs, reports, graphs')
    print('PASS E6/E9 synthetic: incomplete source produces nonzero strict status; untouched fake held-out TEST')

if __name__=='__main__':main()
