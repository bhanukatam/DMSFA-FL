#!/usr/bin/env python3
"""Synthetic file-level tests for multiseed report. Never opens project/test data."""
import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE=Path(__file__).with_name('run_v3_multiseed.py')
spec=importlib.util.spec_from_file_location('multiseed',HERE)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
with tempfile.TemporaryDirectory() as td:
    root=Path(td)
    code=root/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v3/run_dmsfa_fl.py'
    code.parent.mkdir(parents=True);code.write_text('# stub; no training\n')
    args=type('Args',(),{'rounds':5,'epochs':3,'loss':'balanced','candidate_trainings':12,
         'candidate_batch':3,'starting_features':23,'rf_trees':40,'rf_max_depth':16,
         'rf_min_leaf':2})()
    seeds=(42,123,456)
    for seed in seeds:
        tag,relative=mod.runspec(seed,args)
        d=root/relative;d.mkdir(parents=True)
        cfg={'seed':seed,'rounds':5,'epochs':3,'loss':'balanced',
             'max_candidate_trainings':12,'candidate_batch':3,'starting_features':23,
             'rf_trees':40,'rf_max_depth':16,'rf_min_leaf':2,
             'compare_formulations':True,'experiment':'E1'}
        manifest={'config':cfg,'client_count':10,'test_data_accessed':False,
                  'source_sha256':{'runner':'hello','core':'bye'},
                  'feature_names':['a','b'],'label_names':['ok','bad'],
                  'dataset_splits':'clients TRAIN only'}
        (d/'manifest.json').write_text(json.dumps(manifest))
        with (d/'final_validation_summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['method',*mod.METRICS]);w.writeheader()
            for ix,m in enumerate(mod.METHODS):
                r={'method':m,'global_union_macro_f1':.40+seed*.00001+ix*.01,
                   'global_report_mean_client_mask_macro_f1':.39+seed*.00001+ix*.01,
                   'mean_client_features':25-ix,'union_features':32-ix,
                   'quality_success_count':0,'relative_success_count':(1 if ix else 'nan'),
                   'mean_absolute_certification_deficit':.2-ix*.01}
                w.writerow(r)
        (d/'RUN_COMPLETE.txt').write_text('done')
    res=subprocess.run([sys.executable,str(HERE),'--aggregate-only','--seeds','42,123,456'],
        cwd=root,text=True,capture_output=True)
    if res.returncode:raise AssertionError(res.stdout+'\n'+res.stderr)
    assert 'GLOBAL F1: revised wins 3 of 3 seeds' in res.stdout
    assert (root/'DMSFA_Experiments/Experiment_01/Reports/v3_multiseed/E1_v3_multiseed_report.md').is_file()
    assert (root/'DMSFA_Experiments/Experiment_01/Reports/v3_multiseed/paired_statistics.csv').is_file()
    # Deliberately poison the source hash; aggregation should refuse.
    d=root/mod.runspec(456,args)[1]
    obj=json.loads((d/'manifest.json').read_text())
    obj['source_sha256']['core']='tampered'
    (d/'manifest.json').write_text(json.dumps(obj))
    res=subprocess.run([sys.executable,str(HERE),'--aggregate-only','--seeds','42,123,456'],
        cwd=root,text=True,capture_output=True)
    assert res.returncode!=0 and 'Code hashes differ' in res.stdout
print('PASS: three-seed synthetic aggregation; CI/report; invalid source hash rejection')
print('NO PROJECT DATA OR HELD-OUT TEST DATA ACCESSED')
