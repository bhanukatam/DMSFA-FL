#!/usr/bin/env python3
"""Static synthetic tests; never import user training code or read datasets."""
import tempfile,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit_fig1_eq18_eq34_v4 import CHECKS,FILES,generate

def main():
    with tempfile.TemporaryDirectory(prefix='math_alignment_test_') as d:
        root=Path(d)
        for k,relative in FILES.items():
            p=root/relative;p.parent.mkdir(parents=True,exist_ok=True)
            p.write_text('\n'.join(pattern.replace('\\','') for _,_,ck,pattern,_,_ in CHECKS if ck==k))
        # The synthetic files intentionally contain only the required structures.
        # A structural match does NOT prove full semantic correctness.
        rows=generate(root,root/'out')
        assert len(rows)==len(CHECKS) and all(x['evidence_found'] for x in rows)
        (root/FILES['e12']).write_text('selector implementation missing\n')
        try:
            generate(root,root/'out')
        except AssertionError:
            pass
        else:raise AssertionError('Missing selector evidence must fail closed')
        (root/FILES['e12']).unlink()
        try: generate(root,root/'out')
        except FileNotFoundError:pass
        else:raise AssertionError('Missing E12 source must fail closed')
    print('PASS synthetic audit guardrails: incomplete / inconsistent source rejected; no dataset read')
if __name__=='__main__':main()
