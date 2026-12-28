#!/usr/bin/env python3
"""E11: measured *validation-input* inference latency from frozen E2 checkpoints.

No training, no held-out TEST data, no device energy or network claims.
For comparability, times a forward pass with preloaded tensors, including feature
mask multiply, under the existing full-width MLP implementation. CPU/MPS sync.
"""
import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path.cwd()
CORE_DIR = ROOT / 'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'


def get_core():
    if not CORE_DIR.is_dir():
        raise FileNotFoundError(f'Missing installed v4 core: {CORE_DIR}')
    sys.path.insert(0, str(CORE_DIR))
    from dmsfa_core import IDSMLP, read_data
    return IDSMLP, read_data


def synchronize(device):
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize(device)


def benchmark(model, xb, mask, device, warmup=25, repeats=100):
    """Times full batches with mask application; input transfer excluded."""
    assert warmup >= 1 and repeats >= 3 and xb.ndim == 2
    assert mask.shape == (xb.shape[1],)
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(xb * mask)
        synchronize(device)
        ts=[]
        for _ in range(repeats):
            synchronize(device)
            t=time.perf_counter_ns()
            _ = model(xb * mask)
            synchronize(device)
            ts.append((time.perf_counter_ns()-t)/1e6)
    samples=xb.shape[0]
    return {'median_batch_ms':float(statistics.median(ts)),
            'mean_batch_ms':float(statistics.mean(ts)),
            'p95_batch_ms':float(np.percentile(ts,95)),
            'median_ms_per_sample':float(statistics.median(ts)/samples),
            'mean_ms_per_sample':float(statistics.mean(ts)/samples),
            'samples_per_batch':int(samples),'repeat_count':int(repeats)}


def self_test():
    device=torch.device('cpu')
    model=torch.nn.Sequential(torch.nn.Linear(7,8),torch.nn.ReLU(),torch.nn.Linear(8,3)).eval()
    xb=torch.randn(16,7)
    one=torch.ones(7)
    half=one.clone();half[::2]=0
    a=benchmark(model,xb,one,device,2,5)
    b=benchmark(model,xb,half,device,2,5)
    assert a['mean_ms_per_sample']>0 and b['median_batch_ms']>0
    assert a['samples_per_batch']==16 and b['repeat_count']==5
    print('PASS: synchronized forward-pass benchmarking on synthetic data')
    print('NO PROJECT DATA OR HELD-OUT TEST USED')


def load_checkpoint(path):
    try:
        state=torch.load(path,map_location='cpu',weights_only=True)
    except TypeError:
        raise RuntimeError('Please use PyTorch with weights_only=True support for safe checkpoint loading')
    if not isinstance(state,dict):raise ValueError('Invalid state dictionary')
    return state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--results',type=Path)
    p.add_argument('--data-dir',type=Path,default=ROOT/'data/processed')
    p.add_argument('--device',choices=['auto','cpu','mps'],default='auto')
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--warmup',type=int,default=25)
    p.add_argument('--repeats',type=int,default=100)
    p.add_argument('--torch-threads',type=int,default=2)
    p.add_argument('--output-dir',type=Path)
    args=p.parse_args()
    if args.self_test:return self_test()
    if not args.results or not args.results.is_dir():p.error('Supply existing --results directory')
    if min(args.batch_size,args.warmup,args.repeats,args.torch_threads)<1:p.error('Arguments must be positive')
    if args.repeats<3:p.error('Use at least three repetitions')
    torch.set_num_threads(args.torch_threads)
    mps=torch.backends.mps.is_available()
    if args.device=='mps' and not mps:p.error('MPS requested but unavailable')
    device=torch.device('mps' if (args.device=='mps' or args.device=='auto' and mps) else 'cpu')
    manifest=json.loads((args.results/'manifest.json').read_text())
    cfg=manifest['config'];seed=int(cfg['seed']);n_rounds=int(cfg['rounds'])
    if (args.results/'RUN_INCOMPLETE.txt').exists():raise ValueError('Result directory marked incomplete')
    model_shape=manifest['model_architecture'];d,nclasses=int(model_shape[0]),int(model_shape[-1])
    IDSMLP,read_data=get_core()
    names,le,clients,Xv,yv,scaler=read_data(args.data_dir,seed,val_fraction=.20)
    if list(names)!=list(manifest['feature_names']) or len(le.classes_)!=nclasses:
        raise ValueError('Feature/class manifest mismatch; refusing invalid inference comparison')
    if len(clients)!=int(manifest['client_count']):raise ValueError('Client count mismatch')
    history=json.loads((args.results/'mask_history.json').read_text())
    bymethod={}
    for r in history:
        if int(r['round'])==n_rounds:
            bymethod.setdefault(r['method'],{})[int(r['client'])]=r['features']
    if not bymethod:raise ValueError('Final-round masks missing')
    if args.output_dir is None:
        args.output_dir=ROOT/'DMSFA_Experiments/Experiment_11/Results/CurrentInference_Validation'/args.results.name
    out=args.output_dir
    if out.exists():raise FileExistsError(f'Refusing to overwrite previous E11 measurements: {out}')
    out.mkdir(parents=True)
    print(f'E11 inference benchmark: device={device}, seed={seed}, last round={n_rounds}')
    print('TRAIN used to reconstruct train-only scaler; inference uses VALIDATION inputs. TEST not accessed.')
    print('Inputs moved to device BEFORE timing; MASK APPLICATION + FORWARD PASS timed.')
    print('Preprocessing, data transfer, feature acquisition, deployment, and network costs EXCLUDED.')
    print('Dense 39-column MLP architecture is identical for every mask; sparse tensor/model compression NOT implemented.')
    # Read only the first batch, equal across all methods and masks.
    batch=min(len(Xv),args.batch_size)
    if batch<1:raise ValueError('Empty global validation data')
    xb=torch.from_numpy(np.array(Xv[:batch],dtype=np.float32,copy=True)).to(device)
    lookup={name:i for i,name in enumerate(names)}
    rows=[]
    for method,cm in sorted(bymethod.items()):
        ckpt=args.results/f"{method.replace('-','_').replace(' ','_')}_latest.pt"
        if not ckpt.is_file():raise FileNotFoundError(f'Checkpoint missing: {ckpt}')
        state=load_checkpoint(ckpt)
        model=IDSMLP(d,nclasses).to(device).eval()
        model.load_state_dict(state,strict=True)
        model_bytes=int(sum(v.numel()*v.element_size() for v in state.values()))
        if set(cm)!=set(range(len(clients))):raise ValueError(f'Missing masks for method {method}')
        all_masks=[]
        for cid in range(len(clients)):
            f=cm[cid]
            unknown=set(f)-set(lookup)
            if unknown:raise ValueError(f'Unknown selected features: {unknown}')
            mm=np.zeros(d,dtype=np.float32)
            mm[[lookup[name] for name in f]]=1.
            all_masks.append(mm)
        union=np.maximum.reduce(all_masks)
        for label,cid,mask in [('union',None,union)]+[('client',cid,m) for cid,m in enumerate(all_masks)]:
            mt=torch.from_numpy(mask).to(device)
            stats=benchmark(model,xb,mt,device,args.warmup,args.repeats)
            rows.append(dict(method=method,mask_type=label,client='' if cid is None else cid,
                     selected_features=int(mask.sum()),union_features=int(union.sum()),
                     model_parameters=int(sum(v.numel() for v in state.values())),
                     checkpoint_tensors_bytes=model_bytes,device=str(device),**stats))
        print(f'  {method}: client masks {len(all_masks)}, avg features={np.mean([m.sum() for m in all_masks]):.1f}, '
              f'union={int(union.sum())}',flush=True)
    fields=list(rows[0])
    with (out/'e11_inference_per_mask.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    summary=[]
    for method in sorted(bymethod):
        a=[r for r in rows if r['method']==method and r['mask_type']=='client']
        u=[r for r in rows if r['method']==method and r['mask_type']=='union'][0]
        summary.append(dict(method=method,device=str(device),
            client_mean_median_ms_per_sample=statistics.mean(r['median_ms_per_sample'] for r in a),
            client_worst_median_ms_per_sample=max(r['median_ms_per_sample'] for r in a),
            union_median_ms_per_sample=u['median_ms_per_sample'],
            mean_client_features=statistics.mean(r['selected_features'] for r in a),
            union_features=u['union_features'],model_parameters=u['model_parameters'],
            checkpoint_tensors_bytes=u['checkpoint_tensors_bytes'],
            batch_size=batch,iterations=args.repeats))
    with (out/'e11_inference_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    notes=['# E11 Current-protocol inference latency — exploratory hardware timing','',
      f'- Original E2 run: `{args.results}`',f'- Device: `{device}`; torch threads: {args.torch_threads}',
      f'- Batch size: {batch}; warm-ups: {args.warmup}; timed repeated batches: {args.repeats}',
      '- Uses identical global validation-input batch, fitted client-TRAIN scaler, and saved final-round masks.',
      '- Independent *accuracy* certification is NOT recomputed here; this is inference timing only.',
      '- Data loader/read+preprocessing, CPU→device transfer, feature acquisition, selector/training time, and network traffic are EXCLUDED.',
      '- Masks are multiplied into dense tensors; all arms execute the SAME full-width MLP. Reduced selected-feature count does NOT imply reduced FLOPs or sparse inference.',
      '- MPS timing uses explicit synchronization. Per-sample number is batch time divided by batch size; NOT single-event latency.',
      '- Physical IoT CPU/RAM/energy, real uplink/downlink bytes, and on-device deployment remain unmeasured.',
      '- Single-seed, one-device exploratory timing: NOT a multi-seed hardware performance claim.','',
      '| Method | Mean client mask ms/sample | Union mask ms/sample | Mean features | Union features |',
      '| --- | ---: | ---: | ---: | ---: |']
    for x in summary:
        notes.append(f"| {x['method']} | {x['client_mean_median_ms_per_sample']:.7f} | {x['union_median_ms_per_sample']:.7f} | {x['mean_client_features']:.1f} | {x['union_features']} |")
    (out/'E11_MEASURED_INFERENCE_REPORT.md').write_text('\n'.join(notes)+'\n')
    (out/'e11_inference_manifest.json').write_text(json.dumps(dict(source_run=str(args.results),device=str(device),
                 seed=seed,final_round=n_rounds,data_dir=str(args.data_dir),data_scope='TRAIN+VALIDATION data loaded by existing scaler function, TEST untouched',
                 notes='See E11_MEASURED_INFERENCE_REPORT.md',torch_version=torch.__version__,
                 cpu_threads=args.torch_threads,warmup=args.warmup,repeats=args.repeats,batch_size=batch),indent=2))
    print(f'REPORT: {out/"E11_MEASURED_INFERENCE_REPORT.md"}')
    print('VALIDATION ONLY. No held-out TEST accessed. Existing results unchanged.')

if __name__=='__main__':main()
