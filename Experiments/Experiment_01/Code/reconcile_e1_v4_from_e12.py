#!/usr/bin/env python3
"""READ-ONLY upstream E12 validation reuse -> new E1 v4 supporting report.

No training imports or datasets; reads only saved E12 aggregated CSV, E12 full-arm
summary JSON, and the matching completion markers. Does not alter E12 or v3.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

SEEDS=(42,123,456,789,2026)
ARMS=('full','no_resource','no_risk','no_dynamic','no_mask_aware','no_cost_preference')
CAND='E12_5r_3e_cand12_seeds42-123-456-789-2026.csv'
ROOT12=Path('DMSFA_Experiments/Experiment_12')
REPORT_PATH=Path('DMSFA_Experiments/Experiment_01/Reports/Current_v4_From_E12/E1_V4_VALIDATION_REPORT.md')
SOURCE=ROOT12/'Reports/ControlledAblation_v4'/CAND
NEEDED=('seed','variant','round','active_clients','mean_independent_local_certification_macro_f1',
        'global_union_macro_f1','worst_client_certification_macro_f1','mean_client_features',
        'all_round_quality_successes','all_round_resource_violations','method_wall_seconds')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_valid_number(v,key,low=None,high=None):
    try: n=float(v)
    except (ValueError,TypeError): raise ValueError(f'{key}: invalid number {v!r}')
    if not math.isfinite(n) or (low is not None and n<low) or (high is not None and n>high):
        raise ValueError(f'{key}: out of range {n}')
    return n


def validate_and_collect(root):
    src=root/SOURCE
    if not src.is_file(): raise FileNotFoundError(f'Missing official E12 five-seed CSV: {src}')
    with src.open(newline='',encoding='utf8') as f:
        r=csv.DictReader(f)
        if not r.fieldnames or not set(NEEDED)<=set(r.fieldnames):
            raise ValueError('E12 CSV lacks required fields: '+str(sorted(set(NEEDED)-set(r.fieldnames or []))))
        rows=list(r)
    actual=[]
    for row in rows:
        try: seed=int(row['seed'])
        except (ValueError, TypeError): raise ValueError('Invalid seed value')
        actual.append((seed,row['variant']))
    expected={(s,a) for s in SEEDS for a in ARMS}
    if len(rows)!=30 or len(set(actual))!=30 or set(actual)!=expected:
        raise ValueError('E12 CSV is not exact five-seed by six-arm 30/30; refusing incomplete/duplicate study')
    full=[]; sources=[{'path':str(SOURCE),'sha256':sha(src)}]
    for seed in SEEDS:
        row=next(x for x in rows if x['variant']=='full' and int(x['seed'])==seed)
        base=root/ROOT12/'Results/ControlledAblation_v4'/f'seed{seed}_5r_3e_balanced_cand12'/'full'
        summary=base/'summary.json'; marker=base/'RUN_COMPLETE.txt'
        if not summary.is_file() or not marker.is_file():
            raise FileNotFoundError(f'E12 seed {seed} lacks summary.json or RUN_COMPLETE.txt; cannot certify provenance')
        data=json.loads(summary.read_text(encoding='utf8'))
        if data.get('complete') is not True or data.get('variant')!='full' or int(data.get('seed',-1))!=seed:
            raise ValueError(f'E12 seed {seed} summary completion/variant/seed mismatch')
        for k in NEEDED:
            if k in ('variant',):
                continue
            if k not in data: raise ValueError(f'Missing {k} in E12 summary seed {seed}')
            if k=='seed': continue
            csv_val=require_valid_number(row[k],k)
            json_val=require_valid_number(data[k],k)
            if not math.isclose(csv_val,json_val,abs_tol=2e-7,rel_tol=2e-7):
                raise ValueError(f'E12 source mismatch seed {seed} field {k}: CSV {csv_val}, summary {json_val}')
        if int(row['round']) != 5 or int(row['active_clients']) != 10:
            raise ValueError(f'E12 seed {seed} expected final round=5, 10 active clients')
        for k in ('mean_independent_local_certification_macro_f1','global_union_macro_f1','worst_client_certification_macro_f1'):
            require_valid_number(row[k],k,0,1)
        require_valid_number(row['mean_client_features'],'mean_client_features',1,39)
        for k in ('all_round_quality_successes','all_round_resource_violations'):
            require_valid_number(row[k],k,0)
        full.append({k:row[k] for k in NEEDED})
        sources.append({'path':str(summary.relative_to(root)),'sha256':sha(summary)})
        sources.append({'path':str(marker.relative_to(root)),'sha256':sha(marker)})
    return full,sources


def ci95(values):
    n=len(values);m=mean(values);se=stdev(values)/(n**.5)
    half=2.7764451051977987*se # Student-t, 4 d.f.
    return (m-half,m+half)


def run(root,output=None):
    root=root.resolve()
    if not (root/'DMSFA_Experiments').is_dir():
        raise RuntimeError(f'Not project root: {root}')
    full,sources=validate_and_collect(root)
    output=(root/REPORT_PATH) if output is None else output.resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    f=lambda k:[float(r[k]) for r in full]
    m_f1=mean(f('mean_independent_local_certification_macro_f1'))
    rng=ci95(f('mean_independent_local_certification_macro_f1'))
    m_union=mean(f('global_union_macro_f1'))
    m_worst=mean(f('worst_client_certification_macro_f1'))
    m_feat=mean(f('mean_client_features'))
    successes=sum(int(float(r['all_round_quality_successes'])) for r in full)
    violations=sum(int(float(r['all_round_resource_violations'])) for r in full)
    lines=[
    '# E1 — current v4 overall intrusion detection: reused E12 full-arm validation', '',
    '**Source status:** VERIFIED FIVE-SEED CURRENT-v4 SUPPORTING EVIDENCE, NOT A NEW E1 TRAINING RUN.', '',
    'All measurements below come solely from the completed **`full` v4 E12 arm** (five seeds, 10 clients, 5 federated rounds, 3 local epochs, 12 candidate trainings, balanced loss). They are independently certified on each client\'s local certification split, **not held-out TEST performance**.', '',
    '**Completed matched v4 E12 `full` seeds: 5/5.** No E1 training was rerun.', '',
    '## Five-seed endpoint', '',
    '| Metric | Value |', '|---|---:|',
    f'| Mean independent client-local certification Macro-F1 | **{m_f1:.5f}** |',
    f'| Seed SD of certification Macro-F1 | {stdev(f("mean_independent_local_certification_macro_f1")):.5f} |',
    f'| Exploratory 95% t-CI for mean Macro-F1 | [{rng[0]:.5f}, {rng[1]:.5f}] |',
    f'| Mean global union-mask Macro-F1 (optimistic reference; different population) | {m_union:.5f} |',
    f'| Mean worst-client certification Macro-F1 | {m_worst:.5f} |',
    f'| Mean selected features per client | {m_feat:.2f} / 39 |',
    f'| Total original absolute-quality target successes (five seeds × all rounds) | **{successes}** |',
    f'| Total simulated resource-budget violations (five seeds × all rounds) | {violations} |',
    '',
    '## Per-seed final certified Macro-F1', '',
    '| Seed | Local certification Macro-F1 | Worst-client Macro-F1 | Union-mask Macro-F1 | Mean selected features | Quality successes across rounds |',
    '|---:|---:|---:|---:|---:|---:|',
    ]
    for r in full:
        lines.append(f'| {int(r["seed"])} | {float(r["mean_independent_local_certification_macro_f1"]):.5f} | {float(r["worst_client_certification_macro_f1"]):.5f} | {float(r["global_union_macro_f1"]):.5f} | {float(r["mean_client_features"]):.2f} | {int(float(r["all_round_quality_successes"]))} |')
    lines += ['', '## Historical v3 E1: separate and not merged', '',
    '- `Experiment_01/Reports/v3_multiseed/E1_v3_multiseed_report.md` is a five-seed historical **v3** report. The `Sprint_12/E01_sprint_report.md` copy documents v3 original/revised global-validation Macro-F1 means 0.47360/0.47555 with an exploratory paired CI crossing zero.',
    '- **Do not compare these v3 global-validation means directly with the E12 v4 independent local-certification mean above.** Models, selection implementations and evaluation populations are not the same protocol.',
    '', '## Scientific limitations and provenance', '',
    '- Primary evidence here is **E12 reused** (same run IDs), not an independently repeated E1 experiment. Do not count it as independent replication.',
    '- This report validates v4 local certification performance only; it does not supply an original temporal-GRU Fed-FeRe head-to-head, a full-feature same-population baseline, per-class E1 confusion matrices, or an untouched final TEST result.',
    '- The union-mask metric evaluates a different deployment reference and must not be substituted for per-client certification.',
    '- Original manuscript Fig. 1/Eq. 18/Eq. 34 fidelity and absolute quality-minimum sufficiency are still unverified. A nonzero F1 with zero quality-target successes is not evidence of satisfying Eq. 18.',
    '- Simulated resource feasibility does not prove physical energy, CPU, memory or network constraints.',
    '- These five seed checkpoints share one validation dataset; statistical intervals describe seed variation, not new independent deployments.',
    '- This read-only consolidation opened only E12 CSV, five E12 full summary JSON files and five completion markers, not dataset rows or TEST.',
    '', f'**Aggregate source:** `{SOURCE}`', '',
    '**Provenance:** `E1_V4_SOURCE_PROVENANCE.json` in this report folder provides SHA-256 hashes of all inspected inputs.',
    '', '**E1 conclusion:** current-v4 five-seed validation evidence is now traceable; E1 remains **partial for final original-paper performance and head-to-head TEST claims**.', '']
    report='\n'.join(lines)
    with (output.parent/'E1_V4_PER_SEED.csv').open('w',newline='',encoding='utf8') as fo:
        w=csv.DictWriter(fo,fieldnames=NEEDED);w.writeheader();w.writerows(full)
    (output.parent/'E1_V4_SOURCE_PROVENANCE.json').write_text(json.dumps({'origin':'E12 full-arm reclassification as E1 validation evidence','seeds':list(SEEDS),'protocol':'v4 5r 3e cand12 balanced, 10 clients, independently certified','independent_new_training_runs':0,'held_out_test_read':False,'verified_sources':sources},indent=2)+'\n',encoding='utf8')
    output.write_text(report,encoding='utf8')
    print(f'PASS E1: five v4 full-arm source summaries verified and 30/30 E12 ablation CSV checked')
    print(f'E1 v4 local certification Macro-F1 {m_f1:.5f}, 95% exploratory t-CI [{rng[0]:.5f},{rng[1]:.5f}]')
    print(f'E1 quality targets {successes} successes; simulated budget violations {violations}; TEST untouched')
    print('REPORT:',output)
    return output

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path.cwd())
    args=ap.parse_args(); run(args.root)
