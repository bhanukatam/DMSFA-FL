#!/usr/bin/env python3
from pathlib import Path
import tempfile
import subprocess
import sys

script=Path(__file__).with_name('consolidate_e11_evidence_v4.py')
INF='''# E11 — five-seed frozen-model inference timing audit (VALIDATION ONLY)\n\n**Matched seed groups:** 5/5.\n\n| Method | Seeds | Mean ms/sample | Seed SD | 95% t-CI (exploratory) | Union ms/sample | Mean selected features |\n|---|---:|---:|---:|---|---:|---:|\n| DMSFA-FL-QualityFirst | 5 | 0.0010968 | 0.0000167 | [0.0010761, 0.0011175] | 0.0013343 | 27.46 |\n| DMSFA-FL-Revised | 5 | 0.0010835 | 0.0000220 | [0.0010562, 0.0011109] | 0.0011027 | 23.40 |\n| RF-ResourceMatched | 5 | 0.0010882 | 0.0000206 | [0.0010627, 0.0011137] | 0.0010776 | 27.80 |\n| Random Forest Importance | 5 | 0.0010802 | 0.0000250 | [0.0010491, 0.0011113] | 0.0010863 | 28.00 |\n'''
SER='''# E11 — Serialized payload benchmark (offline replay, current 39-feature v4)\n\n- Saved E2 runs analyzed: **5**.\n\n| Method | Seeds | Client-rounds | Mean features | Dense bytes / client-round | Sparse bytes / client-round | Sparse saving |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n| DMSFA-FL-QualityFirst | 5 | 250 | 27.22 | 23303.4 | 20288.8 | 12.94% |\n| DMSFA-FL-Revised | 5 | 250 | 22.78 | 23294.6 | 19142.2 | 17.83% |\n| RF-ResourceMatched | 5 | 250 | 27.60 | 23304.2 | 20385.8 | 12.52% |\n| Random Forest Importance | 5 | 250 | 28.00 | 23305.0 | 20489.0 | 12.08% |\n'''
E9='''# E9 — isolated aggregation operator benchmark using E12 v4 masks\n\n**Complete source seeds:** 5/5.\n\n| Operator | Mean of per-round median operator CPU time (ms) | Synthetic state difference vs other operator |\n|---|---:|---:|\n| dense_fedavg | 0.09839 | 0.002652 |\n| mask_aware | 0.75433 | 0.002652 |\n'''
with tempfile.TemporaryDirectory() as td:
    d=Path(td)
    for name,txt in [('i.md',INF),('s.md',SER),('e.md',E9)]: (d/name).write_text(txt)
    base=[sys.executable,str(script),'--inference',str(d/'i.md'),'--serialization',str(d/'s.md'),'--e9-operator',str(d/'e.md'),'--out',str(d/'out')]
    p=subprocess.run(base,text=True,capture_output=True)
    assert p.returncode==0, (p.stdout,p.stderr)
    report=(d/'out/E11_FINAL_EVIDENCE_AUDIT.md').read_text()
    assert '0.0010968' in report and '12.94%' in report and 'not historical' in report.lower()
    assert (d/'out/E11_FIVESEED_MEASUREMENTS.csv').exists()
    # Reject incomplete source, rather than silently treating it as complete.
    (d/'i.md').write_text(INF.replace('5/5','4/5'))
    bad=subprocess.run(base,text=True,capture_output=True)
    assert bad.returncode!=0
print('PASS E11 consolidation synthetic: five seeds, method alignment, missing-seed rejection')
print('PASS: read-only text-report consolidation; synthetic test files only')
