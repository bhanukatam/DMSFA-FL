#!/usr/bin/env python3
"""E9 read-only aggregation operator microbenchmark on E12 v4 saved masks.

Critical boundary: E12 does not save intermediate per-client updates. This
microbenchmark constructs synthetic, deterministic per-client model states around
E12's final global checkpoint. It measures exact operator CPU time and exact
serialized bytes for these RECONSTRUCTED states, not historical FL traffic or
actual past aggregation durations. No training, TRAIN data or held-out TEST.
"""
from __future__ import annotations
import argparse, copy, csv, hashlib, io, json, math, os, statistics, sys, time
from pathlib import Path
import numpy as np
import torch

CODE=Path(__file__).resolve().parent
PROJECT=CODE.parents[2]
CORE=PROJECT/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
sys.path.insert(0,str(CORE))
from dmsfa_core import fedavg, mask_aware_aggregate

SEEDS=[42,123,456,789,2026]

def exact_serialized_bytes(obj):
    b=io.BytesIO()
    torch.save(obj,b)
    return b.tell()

def sparse_fc1_payload(state, mask):
    """COUNTERFACTUAL CODEC, not used to transmit messages by E12."""
    sel=np.flatnonzero(mask).astype(np.int16)
    payload={k:v.clone() for k,v in state.items() if k!='fc1.weight'}
    payload['fc1_selected_indices']=torch.tensor(sel.astype(np.int32))
    payload['fc1_selected_columns']=state['fc1.weight'][:,sel].contiguous().clone()
    payload['full_input_dimension']=int(len(mask))
    return payload

def assert_state(state, n):
    if 'fc1.weight' not in state:raise ValueError('Missing fc1.weight from checkpoint')
    if state['fc1.weight'].ndim!=2 or state['fc1.weight'].shape[1]!=n:
        raise ValueError('Checkpoint input dimension inconsistent with masks')
    for k,v in state.items():
        if not isinstance(v,torch.Tensor) or not torch.is_floating_point(v):
            raise ValueError(f'Unsupported checkpoint tensor: {k}')

def historical_masks(path, features, rounds, count):
    records=json.loads((path/'mask_history.json').read_text())
    if not isinstance(records,list):raise ValueError('Invalid mask history')
    idx={f:i for i,f in enumerate(features)}
    masks={}
    for r in records:
        key=(int(r['round']),int(r['client']))
        if key in masks:raise ValueError(f'Duplicate historical mask: {key}')
        names=r['features']
        if len(names)!=len(set(names)) or not set(names).issubset(idx):
            raise ValueError(f'Invalid names in mask {key}')
        mask=np.zeros(len(features),bool)
        mask[[idx[name] for name in names]]=True
        masks[key]=mask
    expected={(r,c) for r in range(1,rounds+1) for c in range(count)}
    if set(masks)!=expected:raise ValueError(f'Incomplete E12 masks: missing={sorted(expected-set(masks))[:5]}, extra={sorted(set(masks)-expected)[:5]}')
    return masks

def synthetic_states(base,masks,seed,round_idx,noise_scale):
    """Deterministic synthetic local deltas, never historical trained weights."""
    rng=np.random.default_rng(seed*100000+round_idx*1001)
    out=[]
    for m in masks:
        state={}
        for k,v in base.items():
            scale=noise_scale
            noise=torch.from_numpy(rng.normal(0,scale,size=tuple(v.shape)).astype(np.float32))
            if k=='fc1.weight':
                noise[:,~m]=0.
            state[k]=v.float().clone()+noise
        out.append(state)
    return out

def benchmark_pair(states,weights,masks,base,repeats):
    def aware():return mask_aware_aggregate(states,weights,masks,base)
    def dense():return fedavg(states,weights)
    # Same states and weights across both operators; no optimizer/training included.
    outputs={'mask_aware':aware(),'dense_fedavg':dense()}
    times={'mask_aware':[],'dense_fedavg':[]}
    schedule=['mask_aware','dense_fedavg']
    for _ in range(2):
        for name in schedule:outputs[name] = (aware() if name=='mask_aware' else dense())
    for r in range(repeats):
        for name in (schedule if r%2==0 else schedule[::-1]):
            start=time.perf_counter_ns()
            outputs[name]=(aware() if name=='mask_aware' else dense())
            times[name].append((time.perf_counter_ns()-start)/1e6)
    # Compare outputs descriptively only; a difference does NOT prove higher F1.
    max_delta=max((outputs['mask_aware'][k]-outputs['dense_fedavg'][k]).abs().max().item() for k in base)
    return times,max_delta

def process_seed(seed, args):
    root=Path(args.source_root)
    folder=root/f'seed{seed}_{args.rounds}r_{args.epochs}e_{args.loss}_cand{args.candidate_trainings}'/'full'
    required=['RUN_COMPLETE.txt','manifest.json','mask_history.json','final_model.pt','summary.json']
    if any(not (folder/f).is_file() for f in required):
        raise FileNotFoundError(f'Incomplete E12 seed {seed} full arm: {folder}')
    manifest=json.loads((folder/'manifest.json').read_text())
    conf=manifest.get('config',{})
    for k,v in [('seed',seed),('rounds',args.rounds),('epochs',args.epochs),('candidate_trainings',args.candidate_trainings),('loss',args.loss)]:
        if str(conf.get(k))!=str(v):raise ValueError(f'E12 manifest mismatch seed {seed}: {k}={conf.get(k)} expected {v}')
    if manifest.get('variant')!='full':raise ValueError('E9 must reuse unmodified E12 full arm')
    features=manifest.get('features')
    count=int(manifest.get('clients',0))
    if not isinstance(features,list) or not features or len(set(features))!=len(features) or count<1:
        raise ValueError('Invalid E12 feature/client manifest')
    base=torch.load(folder/'final_model.pt',map_location='cpu',weights_only=True)
    assert_state(base,len(features))
    masks=historical_masks(folder,features,args.rounds,count)
    rows=[]
    for rnd in range(1,args.rounds+1):
        ms=[masks[(rnd,c)] for c in range(count)]
        states=synthetic_states(base,ms,seed,rnd,args.noise_scale)
        # Equal positive weights are a controlled operator benchmark; historical
        # client train sample counts were not stored in E12 output.
        weights=[1.]*count
        times,max_delta=benchmark_pair(states,weights,ms,base,args.repeats)
        dense_bytes=[exact_serialized_bytes(st) for st in states]
        sparse_bytes=[exact_serialized_bytes(sparse_fc1_payload(st,m)) for st,m in zip(states,ms)]
        download_bytes=exact_serialized_bytes(base)
        for method in ['dense_fedavg','mask_aware']:
            rows.append({'seed':seed,'round':rnd,'operator':method,'clients':count,
                'mean_selected_features':float(np.mean([m.sum() for m in ms])),
                'median_operator_ms':float(statistics.median(times[method])),
                'mean_operator_ms':float(statistics.mean(times[method])),
                'counterfactual_dense_uplink_bytes':int(sum(dense_bytes)),
                'counterfactual_sparse_codec_uplink_bytes':int(sum(sparse_bytes)),
                'single_global_downlink_bytes':int(download_bytes),
                'simulated_state_max_operator_difference':float(max_delta),
                'operator_repeats':args.repeats})
    return rows,{'seed':seed,'source':str(folder),'source_model_sha256':hashlib.sha256((folder/'final_model.pt').read_bytes()).hexdigest(),
                 'feature_count':len(features),'clients':count}

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

def run(args):
    torch.set_num_threads(1)
    if args.repeats<3 or args.noise_scale<=0:raise ValueError('Need repeats>=3 and positive noise scale')
    out=Path(args.output_root)
    if (out/'RUN_COMPLETE.txt').exists():
        if args.resume: print('SKIP completed E9 operator study:',out);return
        raise FileExistsError('Refusing to overwrite complete E9 study: '+str(out))
    if out.exists() and any(out.iterdir()):raise FileExistsError('Refusing partial existing E9 output: '+str(out))
    results=[];sources=[]
    for seed in args.seeds:
        one,meta=process_seed(seed,args)
        print('E9 operator seed',seed,'rounds',args.rounds,'rows',len(one),flush=True)
        results+=one;sources.append(meta)
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'E9_OPERATOR_ROUND_METRICS.csv',results)
    from collections import defaultdict
    by=defaultdict(list)
    for r in results:by[r['operator']].append(r)
    lines=['# E9 — isolated aggregation operator benchmark using E12 v4 masks','',
      f'**Complete source seeds:** {len(args.seeds)}/{len(args.seeds)}. Source rounds: {args.rounds}; model states: synthetic local deltas around real saved E12 final global checkpoints.','',
      '| Operator | Mean of per-round median operator CPU time (ms) | Synthetic state difference vs other operator |',
      '|---|---:|---:|']
    for method,parts in by.items():
        lines.append(f"| {method} | {np.mean([p['median_operator_ms'] for p in parts]):.5f} | {np.mean([p['simulated_state_max_operator_difference'] for p in parts]):.6f} |")
    source=by['dense_fedavg']
    dense=np.mean([r['counterfactual_dense_uplink_bytes'] for r in source])
    sparse=np.mean([r['counterfactual_sparse_codec_uplink_bytes'] for r in source])
    dl=np.mean([r['single_global_downlink_bytes'] for r in source])
    lines+=['','## Counterfactual serialization of synthetic local state tensors','',
      '| Measure | Mean bytes per simulated federated round |', '|---|---:|',
      f'| Dense client upload encodings, all clients combined | {dense:.0f} |',
      f'| Counterfactual masked-fc1 sparse upload encodings | {sparse:.0f} |',
      f'| Serialized full global model, one client download | {dl:.0f} |',
      f'| Offline sparse encoding change vs dense | {(sparse/dense-1)*100:+.2f}% |',
      '','### Measurement boundaries','',
      '- The two operator implementations are imported unchanged from the existing v4 `dmsfa_core.py`. Both process identical synthetic local model states and equal artificial client weights.',
      '- E12 saved historical feature masks and final checkpoints, **not each round’s trained client updates or actual client sample weights**. We do not reconstruct those missing records; local perturbations are reproducible synthetic benchmark inputs.',
      '- Operator times are **CPU microbenchmark** latencies for these synthetic updates. They exclude selector training, optimizer, data loading, GPU transfers, networking and communication.',
      '- `torch.save` sizes are exact bytes of serialized **synthetic in-memory payload objects**. They are not historical network transfers, measured wire traffic or the unmodified v4 communication footprint.',
      '- A proposed sparse fc1 codec is counterfactual; **E12 v4 transmits/stores full dense 39-input state tensors**, regardless of feature mask. Savings here must NOT be claimed as achieved by the original code.',
      '- Operator timing and payload are not statistical evidence that mask-aware aggregation improves macro-F1. The independent five-seed E12 E9 supporting comparison remains the proper performance evidence, with an uncertain tiny effect.',
      '- No TRAIN, validation or held-out TEST files were read by this isolated benchmark. E12 experiments and result files remain untouched.',
      '- This complements E9 but **does not complete actual on-wire volume, embedded device profiling, or an end-to-end deployed communication experiment**.','']
    (out/'E9_OPERATOR_REPORT.md').write_text('\n'.join(lines))
    (out/'source_manifest.json').write_text(json.dumps({'source_e12':sources,'bench_protocol':{'seed_list':args.seeds,'rounds':args.rounds,'epochs':args.epochs,'candidate_trainings':args.candidate_trainings,'cpu_threads':1,'warmup':2,'repeats':args.repeats,'synthetic_noise_scale':args.noise_scale,'client_sample_weights':'artificial equal weights', 'historical_client_updates_available':False,'observed_network_packets':False}},indent=2))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(7.1,4))
        methods=['dense_fedavg','mask_aware']
        ax.bar(methods,[np.mean([r['median_operator_ms'] for r in by[m]]) for m in methods])
        ax.set_ylabel('CPU operator time (ms, mean of per-round medians)')
        ax.set_title('E9 isolated synthetic-state aggregation microbenchmark')
        fig.tight_layout();fig.savefig(out/'E9_OPERATOR_CPU_TIME.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(7.1,4))
        ax.bar(['Dense serialized','Counterfactual sparse'],[dense/1024,sparse/1024])
        ax.set_ylabel('Combined uploaded payload size (KiB / synthetic round)')
        ax.set_title('E9 offline encoding comparison (NOT observed network)')
        fig.tight_layout();fig.savefig(out/'E9_OFFLINE_ENCODING.png',dpi=180);plt.close(fig)
    except ImportError:
        print('matplotlib unavailable; report/CSV complete, PNGs omitted')
    (out/'RUN_COMPLETE.txt').write_text('Read-only standalone E9 synthetic-state microbenchmark complete. Not observed network bytes.\n')
    print('\n'+(out/'E9_OPERATOR_REPORT.md').read_text(),flush=True)
    print('E9 REPORT:',out/'E9_OPERATOR_REPORT.md')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_12/Results/ControlledAblation_v4'))
    p.add_argument('--output-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_09/Results/OperatorMicrobenchmark_v4/FiveSeeds'))
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--candidate-trainings',type=int,default=12)
    p.add_argument('--loss',default='balanced')
    p.add_argument('--repeats',type=int,default=12)
    p.add_argument('--noise-scale',type=float,default=.001)
    p.add_argument('--resume',action='store_true')
    run(p.parse_args())
if __name__=='__main__':main()
