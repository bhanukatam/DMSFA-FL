#!/usr/bin/env python3
import csv, tempfile
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
s=spec_from_file_location('audit',Path(__file__).with_name('audit_12_current_v4.py'))
m=module_from_spec(s);s.loader.exec_module(m)
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp);p=root/'DMSFA_Experiments';p.mkdir()
 try:
  m.run(root,root/'out')
 except Exception as e:
  raise AssertionError('Missing files should be reported, not crash the audit') from e
 assert (root/'out/E1_E12_EVIDENCE_LEDGER.csv').exists()
 assert 'NOT VERIFIED' in (root/'out/FINAL_12_EXPERIMENT_AUDIT.md').read_text()
 e12=p/'Experiment_12/Reports/ControlledAblation_v4/E12_5r_3e_cand12_seeds42-123-456-789-2026.csv'
 e12.parent.mkdir(parents=True)
 with e12.open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['seed','variant'])
  for seed in sorted(m.SEEDS):
   for arm in sorted(m.VARIANTS):w.writerow([seed,arm])
 assert m.e12_check(root)['complete']
 with e12.open('a') as f:f.write('42,full\n')
 assert not m.e12_check(root)['complete'], 'Duplicate E12 arm must be rejected'
 print('PASS final E1-E12 audit: missing-source safety, E12 exact 30-arm coverage, duplicate rejection; no project data read.')
