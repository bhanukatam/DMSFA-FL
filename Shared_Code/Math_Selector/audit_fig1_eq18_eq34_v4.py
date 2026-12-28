#!/usr/bin/env python3
"""Read-only static evidence audit for the *installed* DMSFA-FL v4 code.

No imports from the experiment, no training, and no TRAIN/validation/TEST access.
This checks implementation structure, not mathematical or experimental correctness.
"""
import argparse, csv, hashlib, json, re
from pathlib import Path

CORE = 'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
FILES = {
 'main': f'{CORE}/run_dmsfa_fl.py',
 'soft': f'{CORE}/quality_first_formulation.py',
 'core': f'{CORE}/dmsfa_core.py',
 'e12': 'DMSFA_Experiments/Experiment_12/Code/run_e12_ablation.py',
}
MANUSCRIPT_HASH = 'ffc296a54434f44de7cb2644859d6d1f23c634d97cd76cafede328517c62c8d1'

CHECKS = [
 ('FIG1-1','Fig. 1 — local data preprocessing', 'main', r'prepare_disjoint_validation\(clients', 'IMPLEMENTED_STRUCTURE', 'Client validation is partitioned before selector/certification; actual raw IoT traffic acquisition is not deployed.'),
 ('FIG1-2','Fig. 1 / Eq. 3 — client resources', 'core', r'def resource_state\(', 'PROXY_ONLY', 'Resource availability is deterministic simulated CPU/memory/energy/bandwidth, not sensed device measurements.'),
 ('FIG1-3','Fig. 1 — operational attack risk', 'core', r'def risk_state\(', 'PROXY_ONLY', 'Risk is a deterministic synthetic schedule, not an operational detector calibrated on observed traffic.'),
 ('EQ6','Eq. 6 — required risk-dependent quality', 'core', r'def quality_requirement\(', 'FORMULA_PRESENT', 'Q_req=risk*(Qmax-Qmin)+Qmin exists; E5 showed no mask response to tested risk changes.'),
 ('EQ17','Eq. 17 — budget constraint', 'soft', r'if c>budget\+1e-8', 'MODELED_HARD_BUDGET', 'Candidate cost is checked against a scalar modeled budget, not measured hardware limits.'),
 ('EQ18-1','Eq. 18 — hard quality feasibility', 'soft', r"status=\('quality_sufficient_resource_feasible_heuristic' if abs_met", 'NOT_ENFORCED', 'Soft-selector can return an update/mask marked quality_deficient when F1 < target; this is not an Eq. 18 satisfying solution.'),
 ('EQ18-2','Eq. 18 — minimum processing cost', 'soft', r'def quality_first_utility\(', 'OBJECTIVE_MISMATCH', 'Quality-first utility with cost and deficit penalties is not argmin modeled cost over quality-sufficient feasible masks.'),
 ('EQ19','Eq. 19 — Kmin/Kmax cardinality', 'soft', r'kmin<=int\(mask.sum\(\)\)<=kmax', 'IMPLEMENTED_STRUCTURE', 'Cardinality checked for evaluated candidates; does not ensure detection quality.'),
 ('EQ34','Eq. 34 — marginal gain per cost', 'core', r'gain/float\(costs\[j\]\)', 'ALTERNATE_ONLY', 'The legacy bounded select_retrained applies gain/cost, not the selector directly invoked by E12.'),
 ('EQ34-USE','E12 actual selector call', 'e12', r'mask,update,policy=select_quality_first_retrained\(', 'USES_SOFT_SELECTOR', 'E12 all six arms invoke quality-first retrained selector.'),
 ('FIG1-4','Fig. 1 — local IDS training', 'core', r'def train_subset\(', 'IMPLEMENTED_STRUCTURE', 'Dense MLP uses multiplication-masked 39-input tensors, not dimension-pruned inference.'),
 ('FIG1-5','Fig. 1 / Eq. 40–41 — mask-aware aggregation', 'core', r'def mask_aware_aggregate\(', 'IMPLEMENTED_STRUCTURE', 'FC1 columns aggregated only across clients selecting the feature; shared tensors still aggregated densely.'),
 ('FIG1-6','Fig. 1 — iterative global model', 'e12', r'for rnd in range\(args.rounds\)', 'IMPLEMENTED_STRUCTURE', 'E12 has actual federated rounds with state aggregation.'),
 ('E12-CERT','Independent local certification', 'e12', r"evaluate\(update,c\['X_cert'\]", 'IMPLEMENTED_STRUCTURE', 'Certification uses the client X_cert split; report is validation only.'),
 ('E12-GAP','E12 declares Eq18 limitation', 'e12', r'original Eq18 not fully implemented', 'EXPLICITLY_DISCLOSED', 'E12 manuscript-alignment limitation is already acknowledged in run metadata.'),
 ('MAIN-CHOICE','Main runner selector branch', 'main', r'mask,update,policy=select_retrained\(', 'ALTERNATE_AVAILABLE', 'Main runner supports alternate Eq34 bounded selector via original formulation branch.'),
 ('MAIN-DEFAULT','Main runner default configuration', 'main', r"choices=\['original','revised','quality_first'\],default='revised'", 'DEFAULT_IS_REVISED', 'Calling main without --formulation does not use the original Eq34 branch or v4 quality_first branch.'),
 ('COST','Feature-cost calibration', 'core', r'base_costs\.get\(name,1\.0\)', 'PROXY_ONLY', 'Default feature costs are 1.0 each absent calibration: selecting fewer is not proven physical resource savings.'),
 ('E12-TEST','E12 data loading', 'e12', r'prepare_disjoint_validation\(clients', 'VALIDATION_DESIGN', 'E12 calls shared TRAIN/validation loader; held-out TEST not used by the shown E12 read_data path.'),
]

def locate(text, pattern):
    m=re.search(pattern, text, re.MULTILINE)
    return (text.count('\n',0,m.start())+1) if m else None

def generate(root:Path, out:Path, manuscript:Path|None=None, strict=True):
    txt={}; hashes={}; missing=[]
    for key,relative in FILES.items():
        p=root/relative
        if not p.is_file():
            missing.append(relative);continue
        data=p.read_bytes()
        txt[key]=data.decode('utf-8')
        hashes[relative]=hashlib.sha256(data).hexdigest()
    if strict and missing:raise FileNotFoundError('Required read-only sources missing: '+', '.join(missing))
    checked=[]
    for id_,claim,filekey,pattern,status,meaning in CHECKS:
        line=locate(txt.get(filekey,''),pattern)
        checked.append({'id':id_,'manuscript_component':claim,'file':FILES[filekey],
                        'line':line,'evidence_found':line is not None,
                        'status':status if line else 'NOT_VERIFIED','interpretation':meaning})
    if strict and any(not c['evidence_found'] for c in checked):
        raise AssertionError('Source structure differs from audited v4: '+', '.join(c['id'] for c in checked if not c['evidence_found']))
    manuscript_provenance={'source':'Original user-uploaded DMSFA-FL Q1 manuscript (PDF), Fig. 1, Eq. 3/6/17/18/19/34/40/41',
      'audited_reference_sha256':MANUSCRIPT_HASH,'local_pdf_check':'not supplied', 'local_pdf_sha256':None}
    if manuscript is not None:
        if not manuscript.is_file():raise FileNotFoundError(f'PDF path not found: {manuscript}')
        h=hashlib.sha256(manuscript.read_bytes()).hexdigest()
        manuscript_provenance.update(local_pdf_check='exact source match' if h==MANUSCRIPT_HASH else 'DIFFERENT MANUSCRIPT VERSION; REVIEW EQUATIONS',local_pdf_sha256=h)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'CODE_ALIGNMENT_LEDGER.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(checked[0]));w.writeheader();w.writerows(checked)
    (out/'SOURCE_HASHES.json').write_text(json.dumps({'root':str(root),'code_sha256':hashes,'manuscript':manuscript_provenance,'checked_rules':len(checked)},indent=2)+'\n')
    lines=[
      '# Figure 1 / Eq. 18 / Eq. 34 — DMSFA-FL current-v4 code alignment audit',
      '', '**Scope:** read-only source inspection against the supplied Q1 manuscript. This is a static structural audit, **not** independent mathematical verification, a code correctness proof or a new experiment. No TRAIN/validation/TEST data are opened.',
      '',f"**Manuscript:** {manuscript_provenance['source']}; PDF SHA-256 `{MANUSCRIPT_HASH}`.",
      f"**Local PDF:** {manuscript_provenance['local_pdf_check']}.",
      '',f'**Code checks found:** {sum(x["evidence_found"] for x in checked)}/{len(checked)}; source checks are patterns anchored to the files/lines below, **not** pass/fail for manuscript compliance.',
      '', '## Main scientific verdict', '',
      '1. **Fig. 1 topology has recognizable software components:** client preprocessing, simulated resource/risk inputs, dynamic selector, masked local MLP training, mask-aware FC1 aggregation and round-to-round global model updates. The resource monitor and risk estimator are **synthetic schedules**, not operational IoT sensors.',
      '2. **Eq. (18) NOT satisfied by the E12 v4 selection policy:** the manuscript specifies **minimize C(S)** subject to **F1(S) ≥ target**, modeled budget and cardinality bounds. `quality_first_formulation.py` instead maximizes a score containing F1, cost penalty and risk-weighted quality-deficit penalty. It can return `quality_deficient_resource_feasible_quality_first` and a model update even when the hard quality condition fails.',
      '3. **Eq. (34) is present only in a different selector:** `dmsfa_core.select_retrained()` ranks candidate additions by retrained marginal quality gain divided by feature cost. E12 explicitly imports and invokes `select_quality_first_retrained()`, **not** that Eq. (34) selector. The Eq. (34) branch is bounded and does not prove global optimality or infeasibility.',
      '4. **The generic main runner has three formulations:** `original`, `revised` and `quality_first`; the CLI default is `revised`. E12 overrides that choice and calls the quality-first implementation directly. A grep showing both imports in main does **not** imply both are used in E12.',
      '5. **No hardware resource guarantee or original Fed-FeRe advantage:** default feature cost 1.0, synthetic capacities/risk, dense tensors and unmeasured network/energy must stay separate from physical performance claims.',
      '', '## Source-linked evidence ledger', '',
      '| Manuscript/code issue | Source location | Audit classification |', '|---|---|---|',
    ]
    for c in checked:
        loc=(f"`{c['file']}:{c['line']}`" if c['line'] else f"`{c['file']}` (not matched)")
        lines.append(f"| {c['manuscript_component']} | {loc} | **{c['status']}** — {c['interpretation']} |")
    lines+=['', '## Proposed next action (not executed)', '',
      'Freeze a *separate* manuscript-aligned research branch; preserve existing v4/E1–E12 artifacts unchanged. Implement and test a constrained feasible-first selector: if any evaluated candidate meets target and modeled budget, choose lowest-cost among them; otherwise label the bounded search **quality-unmet / not proven infeasible**. Apply Eq. (34) rank to marginal gain per cost where appropriate, with deterministic tie-breaking, cost-calibration records and independent certification. Test with tiny exhaustively enumerable synthetic tasks before large FL runs.',
      '', 'Do **not** automatically label any mask “minimum-sufficient” just because it passed the hard threshold: bounded greedy search does not establish the global minimum over the full feasible set.',
      '', '## Outstanding manual checks', '',
      'Check actual model update ordering against Fig. 1; audit manifest/code hashes for all saved runs; review full risk-policy semantics, per-stage resource accounting, mask-aware numerical aggregation and classifier seed control; compare Eq. (18) and Eq. (34) against the exact version of the manuscript used for submission. None of these are certified by text-pattern matching.',
      '', '## Evidence guardrails', '',
      '- E12 quality-target successes: **0** in the completed five-seed study; zero successes ≠ proven global infeasibility.',
      '- E5 observed no risk-responsive mask changes under its tested conditions.',
      '- Fig. 1 architectural similarity does not establish mathematical/physical fidelity.',
      '- Existing E2 “Fed-FeRe-style” MLP and sequence-length-one GRU are **not** verified reproductions of original Fed-FeRe.',
      '- No completed run, checkpoint, training script, model state or original paper was modified.', '',
    ]
    (out/'FIG1_EQ18_EQ34_ALIGNMENT_AUDIT.md').write_text('\n'.join(lines),encoding='utf-8')
    return checked

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path.cwd())
    ap.add_argument('--out',type=Path,default=Path('DMSFA_Experiments/00_IEEE_Targets/Reports/MathAlignment_v4'))
    ap.add_argument('--manuscript',type=Path,default=None,help='Optional local manuscript PDF to hash/compare with reviewed uploaded PDF')
    args=ap.parse_args()
    checked=generate(args.root.resolve(),args.out.resolve(),args.manuscript)
    print(f'PASS read-only v4 source structural audit: {sum(x["evidence_found"] for x in checked)}/{len(checked)} checks')
    print('E12 selector: quality-first; Eq18 hard-quality objective mismatch; Eq34 is alternate code path')
    print('No TRAIN, validation, TEST, or model training opened')
    print(f'REPORT: {(args.out/"FIG1_EQ18_EQ34_ALIGNMENT_AUDIT.md").resolve()}')
if __name__=='__main__':main()
