#!/usr/bin/env python3
"""Minimal, explicit E1 source mapping update. Backups original audit code.

Does not touch experiment results, training code, data files, other audit entries.
"""
from __future__ import annotations
import argparse
import re
import shutil
from pathlib import Path

NEW_PATH='Experiment_01/Reports/Current_v4_From_E12/E1_V4_VALIDATION_REPORT.md'

def update(root):
    root=root.resolve()
    report=root/'DMSFA_Experiments'/NEW_PATH
    if not report.is_file() or 'VERIFIED FIVE-SEED CURRENT-v4 SUPPORTING EVIDENCE' not in report.read_text(encoding='utf8'):
        raise RuntimeError('E1 v4 validated report not found; run E1 reconciliation first')
    p=root/'DMSFA_Experiments/00_IEEE_Targets/Code/audit_12_current_v4.py'
    if not p.is_file(): raise FileNotFoundError(f'Final audit source absent: {p}')
    original=p.read_text(encoding='utf8')
    block=re.compile(r" dict\(id='E01', title='Overall detection performance'.*?\n\s*gap=.*?\),\n",re.S)
    replacement=(" dict(id='E01', title='Overall detection performance', "
       "state='CURRENT-v4 FIVE-SEED VALIDATION SUPPORTING; FINAL TEST AND BASELINES PENDING',\n"
       "      sources=['"+NEW_PATH+"'],\n"
       "      gap='Current v4 five-seed E12 full-arm local-certification report is verified; historical v3 is separate. No independent E1 repetition, final TEST or faithful original Fed-FeRe baseline; absolute quality target unmet.'),\n")
    matches=list(block.finditer(original))
    if len(matches)!=1: raise RuntimeError(f'Expected exactly one E01 audit entry; found {len(matches)}. Refusing patch.')
    old=matches[0].group(0)
    if "id='E02'" in old or "sources=['" in old and NEW_PATH not in old and 'sources=[]' not in old:
        raise RuntimeError('E01 entry has custom sources; refusing to overwrite manually configured evidence')
    updated=original[:matches[0].start()]+replacement+original[matches[0].end():]
    updated=updated.replace('(E1 has no unique authoritative report configured; for E9 two separate sources are required for full corroboration)',
                            '(E1 v4 evidence is reused from E12 rather than independent E1 training; E9 needs two complementary source reports)')
    if updated==original:
        print('AUDIT E1 mapping already current; no changes needed')
        return p
    if old!=replacement and 'sources=[]' not in old and NEW_PATH not in old:
        raise RuntimeError('Unexpected E01 audit entry; refusing patch')
    backup=p.with_name('audit_12_current_v4_BEFORE_E1_RECONCILIATION.py')
    if not backup.exists(): shutil.copyfile(p,backup)
    compile(updated,str(p),'exec')
    p.write_text(updated,encoding='utf8')
    print('PASS: Updated only E01 audit entry; source file backed up at',backup)
    return p

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path.cwd())
    a=ap.parse_args();update(a.root)
