#!/usr/bin/env python3
"""Synthetic tests only. Do not read any project dataset or result CSV."""
import csv
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent

def load(name,filename):
    spec=importlib.util.spec_from_file_location(name,HERE/filename)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    return mod
rec=load('e1rec','reconcile_e1_v4_from_e12.py')
pat=load('e1patch','patch_e1_audit_mapping.py')

def synth(root):
    base=root/rec.ROOT12/'Results/ControlledAblation_v4'
    fields=list(rec.NEEDED)
    rows=[]
    for seed in rec.SEEDS:
        for v in rec.ARMS:
            obj={'seed':seed,'variant':v,'round':5,'active_clients':10,
                 'mean_independent_local_certification_macro_f1':.4+seed/100000,
                 'global_union_macro_f1':.48,
                 'worst_client_certification_macro_f1':.3,
                 'mean_client_features':27.5,
                 'all_round_quality_successes':0,
                 'all_round_resource_violations':0,
                 'method_wall_seconds':600.0}
            rows.append(obj)
            if v=='full':
                d=base/f'seed{seed}_5r_3e_balanced_cand12'/'full'
                d.mkdir(parents=True,exist_ok=True)
                (d/'summary.json').write_text(json.dumps({**obj,'complete':True}),encoding='utf8')
                (d/'RUN_COMPLETE.txt').write_text('complete',encoding='utf8')
    csvpath=root/rec.SOURCE
    csvpath.parent.mkdir(parents=True,exist_ok=True)
    with csvpath.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    return csvpath

with tempfile.TemporaryDirectory(prefix='test_e1_v4_') as temp:
    root=Path(temp)
    csvpath=synth(root)
    result=rec.run(root)
    assert 'five-seed' in result.read_text().lower()
    assert len(list(csv.DictReader((result.parent/'E1_V4_PER_SEED.csv').open())))==5
    assert len(json.loads((result.parent/'E1_V4_SOURCE_PROVENANCE.json').read_text())['verified_sources'])==11
    # Install only audit source from the already-extracted user ZIP? Test synthetic minimal compatible.
    p=root/'DMSFA_Experiments/00_IEEE_Targets/Code/audit_12_current_v4.py'
    p.parent.mkdir(parents=True)
    p.write_text('EXPS = [\n dict(id=\'E01\', title=\'Overall detection performance\', state=\'PROVISIONAL\',\n      sources=[],\n      gap=\'Missing v4 E1 evidence.\'),\n dict(id=\'E02\',title=\'next\'),\n]\n',encoding='utf8')
    pat.update(root)
    assert rec.REPORT_PATH.as_posix().split('DMSFA_Experiments/')[1] in p.read_text()
    pat.update(root)
    assert p.with_name('audit_12_current_v4_BEFORE_E1_RECONCILIATION.py').is_file()
    # missing-arm safety
    r=list(csv.DictReader(csvpath.open()))
    with csvpath.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rec.NEEDED);w.writeheader();w.writerows(r[:-1])
    try:
        rec.validate_and_collect(root)
        raise AssertionError('Incomplete ablation unexpectedly passed')
    except ValueError as e:
        assert '30/30' in str(e)
    # corruption/missing-source rejection
    with csvpath.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rec.NEEDED);w.writeheader();w.writerows(r)
    x=root/rec.ROOT12/'Results/ControlledAblation_v4/seed42_5r_3e_balanced_cand12/full/summary.json'
    j=json.loads(x.read_text());j['mean_client_features']=1.0;x.write_text(json.dumps(j))
    try:
        rec.validate_and_collect(root)
        raise AssertionError('Mismatched CSV/summary unexpectedly passed')
    except ValueError as e:
        assert 'source mismatch' in str(e)
print('PASS E1 synthetic: exact 30-arm source, 5 E12 full manifests, v3/v4 separation, E01 audit mapping; rejects missing and corrupted sources')
print('PASS synthetic only: no actual project data, validation or TEST opened')
