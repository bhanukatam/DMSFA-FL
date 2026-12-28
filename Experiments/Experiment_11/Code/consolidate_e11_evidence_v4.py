#!/usr/bin/env python3
"""Consolidate existing E11 independent evidence. Does not load datasets or train models."""
from __future__ import annotations
import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path('DMSFA_Experiments/Experiment_11')
INF = ROOT / 'Results/CurrentInference_Validation/Aggregate_5Seeds/E11_INFERENCE_FIVESEED_REPORT.md'
SER = ROOT / 'Results/SerializedPayload_v4/E11_SERIALIZED_PAYLOAD_REPORT.md'
E9 = Path('DMSFA_Experiments/Experiment_09/Results/OperatorMicrobenchmark_v4/FiveSeeds/E9_OPERATOR_REPORT.md')
OUT = ROOT / 'Reports/FinalEvidence_Audit_v4'
METHODS = ['DMSFA-FL-QualityFirst','DMSFA-FL-Revised','RF-ResourceMatched','Random Forest Importance']

def read_file(path):
    if not path.is_file():
        raise RuntimeError(f'MISSING required source: {path}')
    return path.read_text(encoding='utf-8')

def extract_table(doc, expected_headers):
    lines = [ln.strip() for ln in doc.splitlines()]
    for i, line in enumerate(lines):
        if not line.startswith('|'): continue
        h = [x.strip() for x in line.strip('|').split('|')]
        if all(v in h for v in expected_headers):
            records = []
            for ln in lines[i+2:]:
                if not ln.startswith('|'): break
                cells = [x.strip() for x in ln.strip('|').split('|')]
                if len(cells) == len(h): records.append(dict(zip(h,cells)))
            if not records: raise RuntimeError('Empty source Markdown table: '+','.join(expected_headers))
            return records
    raise RuntimeError('Required Markdown table not found: '+','.join(expected_headers))

def num(s):
    return float(str(s).strip().replace(',','').replace('%',''))

def med(d, name, column):
    return num(d[name][column])

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--inference',type=Path,default=INF)
    p.add_argument('--serialization',type=Path,default=SER)
    p.add_argument('--e9-operator',type=Path,default=E9)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--skip-e9',action='store_true',help='Use when E9 operator report is unavailable')
    a = p.parse_args()
    inf = read_file(a.inference); ser = read_file(a.serialization)
    if not re.search(r'Matched seed groups:\*\*\s*5/5',inf):
        raise RuntimeError('Inference report is not a verified complete five-seed result')
    if not re.search(r'Saved E2 runs analyzed:\s*\*\*5\*\*',ser):
        raise RuntimeError('Serialization report is not a verified complete five-seed result')
    ir = extract_table(inf,['Method','Seeds','Mean ms/sample','Mean selected features'])
    sr = extract_table(ser,['Method','Seeds','Dense bytes / client-round','Sparse bytes / client-round','Sparse saving'])
    I = {r['Method']:r for r in ir}; S = {r['Method']:r for r in sr}
    for name in METHODS:
        if name not in I or name not in S: raise RuntimeError(f'Method missing: {name}')
        if int(num(I[name]['Seeds'])) != 5 or int(num(S[name]['Seeds'])) != 5:
            raise RuntimeError(f'Non-five-seed method: {name}')
    rows=[]
    for name in METHODS:
        rows.append({'method':name,
          'inference_ms_per_sample': med(I,name,'Mean ms/sample'),
          'selected_features_inference_final': med(I,name,'Mean selected features'),
          'dense_bytes_per_client_round_offline':med(S,name,'Dense bytes / client-round'),
          'counterfactual_sparse_bytes_per_client_round_offline':med(S,name,'Sparse bytes / client-round'),
          'counterfactual_sparse_saving_pct':med(S,name,'Sparse saving'),
          'source_seeds':5})
    opstr=''
    if not a.skip_e9:
        op = read_file(a.e9_operator)
        if not re.search(r'Complete source seeds:\*\*\s*5/5',op):
            raise RuntimeError('E9 operator source is not complete 5/5')
        eo = extract_table(op,['Operator','Mean of per-round median operator CPU time (ms)'])
        O = {r['Operator']:r for r in eo}
        if not {'dense_fedavg','mask_aware'}.issubset(O):
            raise RuntimeError('E9 operator records incomplete')
        opcol='Mean of per-round median operator CPU time (ms)'
        dense = med(O,'dense_fedavg',opcol); mask = med(O,'mask_aware',opcol)
        opstr=(f'\n### E9 complementary CPU operator microbenchmark\n\n'
          f'Using synthetic client deltas with saved E12 masks, ordinary dense FedAvg took **{dense:.5f} ms** and mask-aware aggregation **{mask:.5f} ms** (approximately **{mask/dense:.2f}×** as long). '
          'These are isolated CPU operator times, not measured deployed communication or end-to-end training time.\n')
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'E11_FIVESEED_MEASUREMENTS.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    method_rows='\n'.join(f"| {r['method']} | {r['selected_features_inference_final']:.2f} | {r['inference_ms_per_sample']:.7f} | {r['dense_bytes_per_client_round_offline']:.1f} | {r['counterfactual_sparse_bytes_per_client_round_offline']:.1f} | {r['counterfactual_sparse_saving_pct']:.2f}% |" for r in rows)
    q,rf = rows[0], rows[2]
    diff=q['inference_ms_per_sample']-rf['inference_ms_per_sample']
    ratio=q['inference_ms_per_sample']/rf['inference_ms_per_sample']
    report=f'''# E11 — consolidated current-v4 resource evidence audit

**Evidence status:** five-seed inference completed; five-seed offline serialization completed; physical deployment/resource proof remains incomplete. **TRAIN/validation inference only; held-out TEST not accessed in the aggregation.**

## 1. Directly measured host MPS inference and offline encoding

| Method | Final mean selected features | Measured MPS ms/sample | Offline dense bytes/client-round | Offline candidate sparse bytes/client-round | Candidate encoding reduction |
|---|---:|---:|---:|---:|---:|
{method_rows}

- Timing protocol: **5 saved seeded checkpoints**, 39-column dense MLP, batch 256, 100 repetitions per stored measurement, masked inputs, MPS synchronization. The time is **median batch latency divided by 256**, *not single-event inference latency*.
- QualityFirst minus resource-matched RF: **{diff:+.7f} ms/sample**, a **{(ratio-1)*100:+.2f}%** difference in mean time; source exploratory paired 95% t-CI **[-0.0000359, +0.0000531] ms/sample** spans zero. **No reliable inference speed advantage demonstrated.**
- Original sparse-FC1 encoder report used saved per-client masks and final model checkpoint tensors as a **counterfactual replay**, not historical client updates or real upload events. Percentages shown are **potential under an additional implemented codec**, not achieved by current v4.
- All approaches retain the **same dense MLP architecture**. Fewer selected features do not imply lower FLOPs, RAM consumption, device energy or throughput gains without sparse kernels and a deployed measurement.
{opstr}
## 2. Evidence classification and remaining gaps

| Requirement | Evidence | Supported conclusion | Missing for deployment claim |
|---|---|---|---|
| Feature selection count | E2/E11 recorded client masks, five seeds | Fewer nonzero/masked input features | Feature acquisition cost on sensor hardware |
| MPS inference latency | E11 five-seed benchmark | Similar amortized dense batch latency | Standalone/event latency, embedded IoT target |
| Computation/feature search | E11 ExistingEvidence audit | Existing v4 selector has substantial host training/search overhead | Direct client-side CPU utilization, energy, peak memory |
| Model serialization | E11 real codec applied offline to saved tensors and masks | Candidate sparse-FC1 bytes under explicit codec | Integrate codec into training loop, decode/aggregate correctly |
| Upload and download traffic | No actual transmitted updates logged | **No achieved network reduction established** | Transport-instrumented FL or honest faithful transport simulation |
| Peak RAM | Process RSS samples available only | Limited process-memory observations | Controlled peak per client and server, per-stage device memory |
| Energy | Proxy budget variables only | **No physical energy measurement** | Measured power/energy on target hardware |

## 3. Scientific conclusion

Current DMSFA-FL v4 reduces the **number of selected input features**, but it has **not shown measurable inference acceleration, deployed network-byte savings, actual energy savings or a guarantee of absolute Eq18 quality feasibility**. The E11 resource study should be labeled **partially complete: strong software measurement and offline codec evidence, deployment gaps unresolved**. Do not conflate simulated client budgets with measured hardware limits.

## 4. Exact input provenance

- Inference: `{a.inference}`
- Offline codec: `{a.serialization}`
{('- E9 operator: `'+str(a.e9_operator)+'`\n') if not a.skip_e9 else ''}
The consolidation script reads only these text reports, creates a CSV/report (and optional figures), and does not load dataset rows, TRAIN, validation or TEST files or rerun experiments.
'''
    (a.out/'E11_FINAL_EVIDENCE_AUDIT.md').write_text(report,encoding='utf-8')
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(9,4.6))
        ax.bar([r['method'].replace('DMSFA-FL-','DMSFA-').replace('Random Forest Importance','RF Importance') for r in rows],[r['inference_ms_per_sample'] for r in rows])
        ax.set_ylabel('Measured amortized MPS time (ms / sample)')
        ax.set_title('E11: dense-MLP masked inference, 5 saved seeds')
        ax.tick_params(axis='x',labelrotation=20)
        fig.tight_layout(); fig.savefig(a.out/'E11_inference_ms_per_sample.png',dpi=170); plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,4.6))
        ax.bar([r['method'].replace('DMSFA-FL-','DMSFA-').replace('Random Forest Importance','RF Importance') for r in rows],[r['counterfactual_sparse_saving_pct'] for r in rows])
        ax.set_ylabel('Potential serialized reduction (%)')
        ax.set_title('E11: counterfactual sparse-FC1 codec (NOT actual traffic)')
        ax.tick_params(axis='x',labelrotation=20)
        fig.tight_layout(); fig.savefig(a.out/'E11_offline_potential_codec_saving.png',dpi=170); plt.close(fig)
    except ImportError:
        print('Optional matplotlib unavailable; report and CSV still complete.')
    print('PASS E11 consolidation: five inference seeds, five offline encoding seeds, valid method matches')
    print('QUALITYFIRST minus RF inference ms/sample:',f'{diff:+.7f}')
    print('REPORT:',a.out/'E11_FINAL_EVIDENCE_AUDIT.md')
    print('No datasets, training, validation rows, or TEST opened by this consolidation.')

if __name__=='__main__':
    try: main()
    except (RuntimeError,ValueError,KeyError) as e:
        print('E11 consolidation FAILED:',e,file=sys.stderr); sys.exit(1)
