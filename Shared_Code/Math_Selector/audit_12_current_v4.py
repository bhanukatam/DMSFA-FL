#!/usr/bin/env python3
"""Strictly read-only, source-provenance audit of current v4 E1-E12 reports.

Does not invoke experiment runners, import training code, or access dataset rows.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

SEEDS = {'42','123','456','789','2026'}
VARIANTS = {'full','no_resource','no_risk','no_dynamic','no_mask_aware','no_cost_preference'}
BASE = Path('DMSFA_Experiments')
REPORT_DIR = BASE / '00_IEEE_Targets/Reports/FinalAudit_v4'

# Conservative interpretations of the official E1-E12 specification, not an
# automatic claim that the objectives have been demonstrated.
EXPS = [
 dict(id='E01', title='Overall detection performance', state='CURRENT-v4 FIVE-SEED VALIDATION SUPPORTING; FINAL TEST AND BASELINES PENDING',
      sources=['Experiment_01/Reports/Current_v4_From_E12/E1_V4_VALIDATION_REPORT.md'],
      gap='Current v4 five-seed E12 full-arm local-certification report is verified; historical v3 is separate. No independent E1 repetition, final TEST or faithful original Fed-FeRe baseline; absolute quality target unmet.'),
 dict(id='E02', title='Existing feature-selection comparisons', state='PARTIAL / HEAD-TO-HEAD GOAL NOT MET',
      sources=['Experiment_02/Reports/FedFeRe_SameProtocol_MLP/FEDFERE_SAMEPROTOCOL_REPORT.md'],
      gap='FFS, BFE and GA under one fair protocol not verified; same-MLP Fed-FeRe-style adaptation is not original GRU Fed-FeRe. ≥10% relative gain unproven.'),
 dict(id='E03', title='Minimum-sufficient feature selection', state='VALIDATION FIVE-SEED, TARGET INFEASIBLE',
      sources=['Experiment_03/Results/FeasibilityGrid_v4/Aggregate_5Seeds/E3_FIVESEED_FEASIBILITY_REPORT.md'],
      gap='Bounded K grid found no quality-target-feasible candidate; no proof of minimal sufficiency or final TEST.'),
 dict(id='E04', title='Resource-aware selection', state='VALIDATION FIVE-SEED, SIMULATED RESOURCES',
      sources=['Experiment_04/Reports/ResourceProfiles_v4/E4_FIVESEED_REPORT.md',
               'Experiment_04/Results/ResourceProfiles_v4/Aggregate_5Seeds/E4_FIVESEED_REPORT.md'],
      gap='Capacity inputs are proxy profiles; client CPU/peak RAM/energy are not physically measured.'),
 dict(id='E05', title='Risk-aware adaptation', state='VALIDATION FIVE-SEED, NO RISK MASK RESPONSE',
      sources=['Experiment_05/Reports/ControlledRisk_v4/E5_FIVESEED_REPORT.md',
               'Experiment_05/Results/ControlledRisk_v4/Aggregate_Risk_5Seeds/E5_FIVESEED_REPORT.md'],
      gap='Risk targets vary, but selected masks and F1 did not change across tested risk levels; 0/150 quality passes.'),
 dict(id='E06', title='Dynamic resource/risk adaptation', state='RESOURCE-SHOCK FIVE-SEED COMPLETE; RISK SHOCK MISSING',
      sources=['Experiment_06/Reports/ControlledShock_v4/E6_SHOCK_REPORT.md',
               'Experiment_06/Results/ControlledShock_v4/Aggregate_5Seeds/E6_SHOCK_REPORT.md'],
      gap='Resource shock verified with simulated budget; no independently controlled risk shock, physical switching overhead or Eq18 guarantee.'),
 dict(id='E07', title='Binary and multiclass detection', state='VALIDATION FIVE-SEED, IMPORTANT QUALITY FAILURES',
      sources=['Experiment_07/Reports/BinaryMulticlass_v4/E7_FIVESEED_REPORT.md',
               'Experiment_07/Results/BinaryMulticlass_v4/Aggregate_5Seeds/E7_FIVESEED_REPORT.md'],
      gap='Both tasks trail full-feature FedAvg, benign false alarms high, rare attack recall low; final TEST pending.'),
 dict(id='E08', title='IID/non-IID federated learning', state='FIVE-SEED IID/NON-IID COMPLETE; BASELINES MISSING',
      sources=['Experiment_08/Reports/IID_nonIID_v4/E8_FIVESEED_REPORT.md',
               'Experiment_08/Results/IID_nonIID_v4/Aggregate_5Seeds/E8_FIVESEED_REPORT.md'],
      gap='Controlled IID vs label-skew comparison ran; official centralized, local-only and FedAvg baselines not included.'),
 dict(id='E09', title='Mask-aware aggregation', state='FIVE-SEED ABLATION + OFFLINE OPERATOR BENCHMARK; INCONCLUSIVE BENEFIT',
      sources=['Experiment_09/Reports/E12_v4_Supporting/E9_SUPPORTING_REPORT.md',
               'Experiment_09/Reports/OperatorMicrobenchmark_v4/E9_OPERATOR_REPORT.md'],
      gap='Macro-F1 advantage CI crosses zero; operator slower on synthetic CPU input; no actual saved wire traffic or deployed sparse codec.'),
 dict(id='E10', title='Client scaling and heterogeneity', state='FIVE-SEED SHORT-PROTOCOL EXPLORATORY COMPLETE',
      sources=['Experiment_10/Reports/Scalability_v4/E10_SCALABILITY_REPORT.md',
               'Experiment_10/Results/Scalability_v4/Aggregate_5Seeds/E10_SCALABILITY_REPORT.md'],
      gap='2r/2e/6-candidate protocol, non-IID skew changes with client count; physical network and joint resource-profile scaling not established.'),
 dict(id='E11', title='Computation, memory, latency, communication', state='FIVE-SEED HOST/INFERENCE + OFFLINE CODEC, DEPLOYMENT PARTIAL',
      sources=['Experiment_11/Reports/FinalEvidence_Audit_v4/E11_FINAL_EVIDENCE_AUDIT.md'],
      gap='No measured device energy, on-wire bytes, stage-resolved client peak RAM or deployed sparse-model advantage.'),
 dict(id='E12', title='Ablation, sensitivity, statistics', state='SIX-ARM FIVE-SEED VALIDATION; EQUALITY/RISK/QUALITY LIMITATIONS',
      sources=['Experiment_12/Reports/ControlledAblation_v4/E12_5r_3e_cand12_seeds42-123-456-789-2026.md'],
      gap='0 Eq18 quality-target successes; no-risk identical; no-cost-preference is not full minimum-sufficiency removal; sensitivity grid not all jointly verified.'),
]


def resolve_sources(root: Path, paths: list[str]):
    """Each experiment has ordered aliases; all must remain within experiments folder."""
    for rel in paths:
        p = root / BASE / rel
        if p.is_file():
            return p
    return None


def file_hash(p: Path):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def e12_check(root):
    p=root/BASE/'Experiment_12/Reports/ControlledAblation_v4/E12_5r_3e_cand12_seeds42-123-456-789-2026.csv'
    out={'csv':str(p.relative_to(root)),'found':p.is_file(),'complete':False,'rows':0,'missing_arms':[]}
    if not p.is_file(): return out
    with p.open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    out['rows']=len(rows)
    if not rows or not {'seed','variant'}.issubset(rows[0]):
        out['warning']='CSV lacks seed/variant column';return out
    pairs=[(str(r['seed']).strip(), str(r['variant']).strip()) for r in rows]
    expected={(s,v) for s in SEEDS for v in VARIANTS}
    out['missing_arms']=[f'{s}:{v}' for s,v in sorted(expected-set(pairs))]
    out['unexpected_arms']=[f'{s}:{v}' for s,v in sorted(set(pairs)-expected)]
    out['complete']=(len(rows)==30 and len(set(pairs))==30 and set(pairs)==expected)
    return out


def run(root:Path,out:Path):
    if not (root/BASE).is_dir():
        raise RuntimeError(f'Not a DMSFA-FL project root (missing {root/BASE})')
    out.mkdir(parents=True,exist_ok=True)
    status=[]
    manifest=[]
    for x in EXPS:
        p=resolve_sources(root,x['sources'])
        record={k:v for k,v in x.items() if k!='sources'}
        record['found']=bool(p)
        record['source_relpath']=str(p.relative_to(root)) if p else ''
        record['source_sha256']=file_hash(p) if p else ''
        record['source_five_seed_token']=bool(p and re.search(r'(?<!\d)5\s*/\s*5(?!\d)',p.read_text(encoding='utf-8',errors='replace')))
        status.append(record)
        if p: manifest.append({'experiment':x['id'],'path':record['source_relpath'],'sha256':record['source_sha256']})
    e12=e12_check(root)
    e9_operator=root/BASE/'Experiment_09/Reports/OperatorMicrobenchmark_v4/E9_OPERATOR_REPORT.md'
    e9_operator_found=e9_operator.is_file()
    # File presence only; neither claim to audit original training nor certify
    # that having a report equals satisfying its SCI research objective.
    with (out/'E1_E12_EVIDENCE_LEDGER.csv').open('w',encoding='utf-8',newline='') as f:
        cols=['id','title','state','found','source_five_seed_token','source_relpath','source_sha256','gap']
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(status)
    (out/'E1_E12_SOURCE_MANIFEST.json').write_text(json.dumps({'entries':manifest,'e12':e12,'e9_operator_report_found':e9_operator_found,'audit_mode':'local read-only report audit','held_out_test_access':False},indent=2)+'\n',encoding='utf-8')
    rows='\n'.join(f"| {x['id']} | {x['state']} | {'FOUND' if x['found'] else 'NOT VERIFIED'} |" for x in status)
    found=sum(x['found'] for x in status)
    deficiencies='\n'.join(f"- **{x['id']}:** {x['gap']}" for x in status)
    missing='\n'.join(f"- **{x['id']}** — {', '.join(x['sources']) if x['sources'] else 'No unique authoritative E1 report configured; requires manual identification'}" for x in EXPS if not any(y['id']==x['id'] and y['found'] for y in status)) or 'None; all configured primary sources found.'
    report=f'''# DMSFA-FL — current-v4 12-experiment scientific evidence audit

**Audit scope:** local saved Markdown reports only. Read-only source and SHA-256 checks. This script never loads the training, validation or held-out TEST datasets, imports training code, or runs an experiment. The report does **not** independently verify source-code correctness, statistics, or the mathematical Eq. (18) implementation.

**Source reports present:** {found}/12 experiment categories (E1 v4 evidence is reused from E12 rather than independent E1 training; E9 needs two complementary source reports). **Presence is not scientific completeness.**

**E9 complementary CPU operator report:** {'FOUND' if e9_operator_found else 'NOT VERIFIED'} (`{e9_operator.relative_to(root)}`). This is distinct from the five-seed E12 E9 ablation report.

| Experiment | Evidence classification from current project | Primary source |
|---|---|---|
{rows}

## Full official-objective gap ledger

{deficiencies}

## E12 strict ablation completeness check

- Expected 5 seeds × 6 variants = **30 distinct runs**.
- Exact five-seed CSV: `{e12['csv']}`.
- Found: **{e12['found']}**; records: **{e12['rows']}**; exact six-arm 5×6 coverage: **{e12['complete']}**.
- Missing arms: {', '.join(e12['missing_arms']) if e12['missing_arms'] else 'none'}.

## Sources still needing verification or authoritative path

{missing}

## Publication gates — still open

1. Original manuscript Figure 1, Eq. (18), Eq. (34), quality/resource/risk semantics and code must be audited line-by-line; do not silently substitute a redesigned architecture.
2. Original base paper Fed-FeRe (temporal GRU) has **not** been faithfully reproduced with matched data/protocol. The target ≥10% **relative** improvement in paired Macro-F1 remains unproven.
3. Official E2 FFS/BFE/GA and E8 centralized/local-only/FedAvg comparisons need explicit verified evidence; E6 controlled risk shocks and E12 true minimum-sufficiency ablation remain gaps.
4. E3 and E12 cannot claim a minimum feature set satisfying absolute risk-dependent quality when quality targets are not met. E5 no-risk response is an important negative result.
5. Five-seed validation is not final held-out TEST performance. Earlier historical studies already exposed a test set, so a genuinely independent final evaluation needs documented provenance and a frozen protocol.
6. Physical peak RAM, energy, actual serialized/transmitted bytes, and embedded deployment must not be inferred from proxy budgets, offline codecs or host MPS timing. E9 operator CPU microbenchmark is not end-to-end network speed.
7. Report negative findings and confidence intervals; no E6 switching improvement should be called free of search overhead, and no E7 96% binary accuracy should hide benign false-positive failures.

**Audit verdict: NOT YET PAPER-READY for all original SCI claims.** Some five-seed experiment protocols have complete executed arms, but several official scientific objectives and deployment measurements remain unmet. No rerun is initiated by this audit.
'''
    (out/'FINAL_12_EXPERIMENT_AUDIT.md').write_text(report,encoding='utf-8')
    print('READ-ONLY FINAL AUDIT: report categories with primary source',f'{found}/12')
    print('E12 30-arm CSV verified:',e12['complete'],'rows=',e12['rows'])
    for x in status:
        print(f"{x['id']}: {'FOUND' if x['found'] else 'SOURCE NOT VERIFIED'} | {x['state']}")
    print('REPORT:',out/'FINAL_12_EXPERIMENT_AUDIT.md')
    print('LEDGER:',out/'E1_E12_EVIDENCE_LEDGER.csv')
    print('VERDICT: Not yet publication ready for every original claim. No training/data/TEST read.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path.cwd(),help='DMSFA-FL project root')
    p.add_argument('--out',type=Path,default=REPORT_DIR)
    a=p.parse_args()
    root=a.root.resolve();out=a.out if a.out.is_absolute() else root/a.out
    run(root,out)
