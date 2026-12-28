#!/usr/bin/env python3
"""Summarize matched 2-loss × 2-method E7 pilot, incomplete arms are errors."""
import argparse,json,math
from pathlib import Path

def aggregate(root,seed=42,rounds=2,epochs=2,candidates=6,clients=10):
    root=Path(root)
    stem=f'seed{seed}_{rounds}r_{epochs}e_cand{candidates}_clients{clients}'
    vals={}
    lines=['# E7 class-aware training-loss pilot — VALIDATION ONLY','',
      f'Protocol: seed {seed}, {rounds} rounds, {epochs} local epochs, {candidates} selector candidates, {clients} clients.',
      'Both DMSFA-FL and full-feature FedAvg have the same treatment per loss. Original v4 architecture, masks, resource policy and FL procedures unchanged except newly trained weights.',
      '', '| Loss | Method | Global validation Macro-F1 | Features |', '|---|---|---:|---:|']
    for loss in ('balanced','focal'):
        for method in ('dmsfa','full_fedavg'):
            folder=root/loss/stem/'multiclass'/method
            if not (folder/'RUN_COMPLETE.txt').is_file() or not (folder/'FOCAL_PILOT_PROVENANCE.json').is_file():
                raise FileNotFoundError(f'Incomplete arm: {folder}')
            s=json.loads((folder/'summary.json').read_text())
            p=json.loads((folder/'FOCAL_PILOT_PROVENANCE.json').read_text())
            assert s['task']=='multiclass' and s['method']==method and s['seed']==seed and p['loss']==loss
            assert s['no_test_access'] and s['complete']
            vals[(loss,method)]=float(s['mean_global_val_mask_macro_f1'])
            lines.append(f"| {loss} | {method} | {vals[(loss,method)]:.5f} | {s['mean_features']:.2f} |")
    lines.extend(['','## Fair comparisons',''])
    for loss in ('balanced','focal'):
        d=vals[(loss,'dmsfa')];f=vals[(loss,'full_fedavg')];target=1.05*f
        gain=100*(d/f-1) if f else float('nan')
        lines.append(f'- **{loss}:** DMSFA {d:.5f} versus FedAvg {f:.5f}: relative difference **{gain:+.2f}%**. +5% target **{target:.5f}**; achieved **{d>=target}**.')
    lines.append('')
    strongest=max(vals[('balanced','full_fedavg')],vals[('focal','full_fedavg')])
    enhanced=vals[('focal','dmsfa')]
    lines.append(f'- **Strict all-included FedAvg controls:** strongest FedAvg={strongest:.5f}; focal DMSFA={enhanced:.5f}; +5% threshold={1.05*strongest:.5f}; pass={enhanced>=1.05*strongest}.')
    for method in ('dmsfa','full_fedavg'):
        b=vals[('balanced',method)];f=vals[('focal',method)]
        lines.append(f'- **Within {method}:** focal versus balanced Macro-F1 delta {f-b:+.5f} ({(f/b-1)*100:+.2f}% relative).')
    lines.extend(['','## Limitations','',
      '- Fast pilot is NOT matched to historical five-round/five-seed E7 results; never mix their scores.',
      '- Any positive pilot result is exploratory and requires the original protocol and five seeds.',
      '- Balanced and focal are separate trained models. Original E7 outcomes remain unchanged.',
      '- Candidate feature-selection may differ across losses; report both feature counts and modeled constraint outcomes.',
      '- TEST untouched by these training/validation-only scripts. No original Eq18 hard-quality guarantee or Fed-FeRe reproduction.',
      '- Do not claim 5% superiority unless DMSFA beats **the strongest similarly treated baseline** in matched results.',
    ])
    text='\n'.join(lines)+'\n'
    out=root/'FastPilot_Aggregate';out.mkdir(parents=True,exist_ok=True)
    (out/'E7_FOCAL_FAIR_REPORT.md').write_text(text)
    (out/'E7_FOCAL_FAIR_SUMMARY.json').write_text(json.dumps({'protocol':{'seed':seed,'rounds':rounds,'epochs':epochs,'candidates':candidates,'clients':clients},'scores':{f'{a}_{b}':v for (a,b),v in vals.items()},'five_pct_pass':{x:vals[(x,'dmsfa')]>=1.05*vals[(x,'full_fedavg')] for x in ['balanced','focal']},'focal_dmsfa_vs_strongest_fedavg_5pct':enhanced>=1.05*strongest},indent=2)+'\n')
    print(text)
    print('REPORT:',out/'E7_FOCAL_FAIR_REPORT.md')
    return vals

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--rounds',type=int,default=2)
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--candidate-trainings',type=int,default=6)
    p.add_argument('--clients',type=int,default=10)
    a=p.parse_args()
    aggregate(a.root,a.seed,a.rounds,a.epochs,a.candidate_trainings,a.clients)
