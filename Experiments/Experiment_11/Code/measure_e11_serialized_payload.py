#!/usr/bin/env python3
"""E11: measure exact serialized model payload sizes for explicit dense vs sparse-FC1 codecs.

Uses the saved final checkpoint tensors and each round's actual feature masks from E2.
This is an OFFLINE REPLAY: global final model tensor VALUES stand in for unrecorded
client updates; payload SHAPES and byte sizes are measured by real encoding. It is
NOT historical network transmission, NOT implemented FL compression, and cannot
be called traffic actually sent in the preceding E2 training runs.

No training, dataset access, network access or held-out testing.
"""
from __future__ import annotations
import argparse, csv, hashlib, io, json, struct, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

HEADER = b'DMFL_PAYLOAD_V1\x00'


def pack_u16(x): return struct.pack('<H', x)
def pack_u32(x): return struct.pack('<I', x)
def pack_u64(x): return struct.pack('<Q', x)


def encode_state(state, indices, d, sparse=False):
    """Deterministic uncompressed binary encoding, with mask indices for BOTH arms."""
    if d > 65535: raise ValueError('Too many features for uint16 mask index')
    idx = sorted({int(x) for x in indices})
    if not idx or idx[0] < 0 or idx[-1] >= d:
        raise ValueError('Invalid/empty feature mask')
    if 'fc1.weight' not in state:
        raise ValueError('Expected manuscript MLP first-layer key fc1.weight')
    if state['fc1.weight'].ndim != 2 or state['fc1.weight'].shape[1] != d:
        raise ValueError('First-layer width mismatch')
    out = io.BytesIO()
    out.write(HEADER)
    out.write(b'\x01' if sparse else b'\x00')
    out.write(pack_u16(len(state)))
    out.write(pack_u16(len(idx)))
    for j in idx: out.write(pack_u16(j))
    for name, tensor in sorted(state.items()):
        if hasattr(tensor, 'detach'):
            arr = tensor.detach().to('cpu').contiguous().numpy()
        else:
            arr = np.asarray(tensor)
        if sparse and name == 'fc1.weight':
            arr = arr[:, idx]
        arr = np.ascontiguousarray(arr)
        namebuf = name.encode('utf-8')
        dtypebuf = arr.dtype.str.encode('ascii')
        if len(namebuf)>65535 or len(dtypebuf)>255 or arr.ndim>255:
            raise ValueError('Invalid tensor metadata size')
        out.write(pack_u16(len(namebuf))); out.write(namebuf)
        out.write(struct.pack('<B', arr.ndim))
        for size in arr.shape: out.write(pack_u32(int(size)))
        out.write(struct.pack('<B', len(dtypebuf))); out.write(dtypebuf)
        raw = arr.tobytes(order='C')
        out.write(pack_u64(len(raw))); out.write(raw)
    return out.getvalue()


def decode_state(payload, d):
    """Verify the candidate representation is parseable and can reconstruct dense tensors."""
    f=io.BytesIO(payload)
    if f.read(len(HEADER))!=HEADER:raise ValueError('Invalid payload header')
    kind=f.read(1)
    if kind not in (b'\x00', b'\x01'):raise ValueError('Invalid payload kind')
    def read_count(fmt):
        n=struct.calcsize(fmt); b=f.read(n)
        if len(b)!=n:raise ValueError('Truncated payload')
        return struct.unpack(fmt,b)[0]
    nt=read_count('<H');ni=read_count('<H')
    indices=[read_count('<H') for _ in range(ni)]
    if len(set(indices))!=ni or indices!=sorted(indices) or not indices or max(indices)>=d:
        raise ValueError('Malformed indices')
    result={}
    for _ in range(nt):
        n=read_count('<H');name=f.read(n).decode('utf-8');ndim=read_count('<B')
        shape=tuple(read_count('<I') for _ in range(ndim))
        dt_len=read_count('<B');dt=np.dtype(f.read(dt_len).decode('ascii'))
        raw_len=read_count('<Q');blob=f.read(raw_len)
        if len(blob)!=raw_len or raw_len!=int(np.prod(shape))*dt.itemsize:
            raise ValueError('Wrong tensor length')
        arr=np.frombuffer(blob,dtype=dt).copy().reshape(shape)
        if kind==b'\x01' and name=='fc1.weight':
            full=np.zeros((shape[0],d),dtype=dt)
            full[:,indices]=arr;arr=full
        if name in result:raise ValueError('Duplicate tensor name')
        result[name]=arr
    if f.read(1):raise ValueError('Trailing payload data')
    return result,indices,kind==b'\x01'


def self_test():
    import torch
    model=torch.nn.Sequential() # State dict assembled with canonical names.
    state={'fc1.weight': torch.arange(28,dtype=torch.float32).reshape(4,7),
           'fc1.bias':torch.randn(4), 'fc2.weight':torch.randn(3,4), 'fc2.bias':torch.zeros(3)}
    mask=[0,2,6]
    a=encode_state(state,mask,7,False)
    b=encode_state(state,mask,7,True)
    assert len(b)<len(a)
    ad, ai, asp = decode_state(a,7)
    bd, bi, bsp = decode_state(b,7)
    assert ai==bi==mask and not asp and bsp
    assert np.array_equal(ad['fc1.weight'],state['fc1.weight'].numpy())
    expected=state['fc1.weight'].numpy().copy()
    expected[:,[1,3,4,5]]=0
    assert np.array_equal(bd['fc1.weight'],expected)
    for k in state:
        if k!='fc1.weight':assert np.array_equal(ad[k],bd[k])
    print('PASS: real dense and compressed-FC1 serialization, mask inclusion, decoder roundtrip')
    print('NO project data, training, network access, or held-out TEST used')


def load_state(path):
    import torch
    state=torch.load(path,map_location='cpu',weights_only=True)
    if not isinstance(state,dict) or not state or not all(hasattr(t,'shape') for t in state.values()):
        raise ValueError('Not a model state_dict: '+str(path))
    return state


def write_csv(path, rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def analyze_run(run):
    import torch
    manifest=json.loads((run/'manifest.json').read_text())
    cfg=manifest['config'];seed=int(cfg['seed']);n_rounds=int(cfg['rounds']);d=len(manifest['feature_names'])
    n_clients=int(manifest['client_count'])
    if d!=39: raise ValueError(f'Expected CICIoT2023 39-feature MLP, got d={d}: {run}')
    if (run/'RUN_INCOMPLETE.txt').exists():raise ValueError('Run marked incomplete')
    names={name:i for i,name in enumerate(manifest['feature_names'])}
    history=json.loads((run/'mask_history.json').read_text())
    groups=defaultdict(list)
    for record in history:
        key=(str(record['method']),int(record['round']),int(record['client']))
        if not 1<=key[1]<=n_rounds or not 0<=key[2]<n_clients:
            raise ValueError('Invalid client/round index')
        if len(groups[key]):raise ValueError(f'Duplicate mask for {key}')
        unknown=set(record['features'])-set(names)
        if unknown:raise ValueError(f'Unknown feature names {unknown}')
        groups[key]=[names[x] for x in record['features']]
    methods=sorted(set(k[0] for k in groups))
    if not methods:raise ValueError(f'No method masks: {run}')
    rows=[];meta=[]
    for method in methods:
        ckpt=run/(method.replace('-','_').replace(' ','_')+'_latest.pt')
        if not ckpt.is_file():raise FileNotFoundError(f'Missing method checkpoint {ckpt}')
        state=load_state(ckpt)
        if tuple(state['fc1.weight'].shape)[1]!=d:raise ValueError('Bad FC1 checkpoint width')
        sha=hashlib.sha256(ckpt.read_bytes()).hexdigest()
        # Decoder is checked with the actual last-round client-0 mask.
        lastmask=groups[(method,n_rounds,0)]
        packed=encode_state(state,lastmask,d,sparse=True)
        decoded,idx,is_sparse=decode_state(packed,d)
        expected=state['fc1.weight'].detach().cpu().numpy()[:,sorted(lastmask)]
        if not np.array_equal(decoded['fc1.weight'][:,sorted(lastmask)],expected):
            raise ValueError('Actual checkpoint sparse roundtrip failed')
        if not np.all(decoded['fc1.weight'][:,sorted(set(range(d))-set(lastmask))]==0):
            raise ValueError('Decoder failed to clear missing features')
        meta.append({'run':run.name,'method':method,'checkpoint_sha256':sha,
                     'state_dict_keys':sorted(state),'feature_count':d,'seed':seed})
        for rnd in range(1,n_rounds+1):
            for client in range(n_clients):
                indices=groups.get((method,rnd,client))
                if not indices:raise ValueError(f'Missing mask {method} round {rnd} client {client}')
                dense=encode_state(state,indices,d,False)
                sparse=encode_state(state,indices,d,True)
                if len(sparse)>len(dense):raise ValueError('Unexpected oversized sparse payload')
                rows.append(dict(seed=seed,run=run.name,method=method,round=rnd,client=client,
                         selected_features=len(set(indices)),full_features=d,
                         dense_payload_bytes=len(dense),sparse_payload_bytes=len(sparse),
                         bytes_saved=len(dense)-len(sparse),
                         percent_saved=100*(len(dense)-len(sparse))/len(dense),
                         payload_type='offline_serialization_from_final_checkpoint_and_historical_masks',
                         actual_network_bytes='NOT_MEASURED'))
    return rows,meta


def generate_report(out, runs, rows, summaries):
    s=['# E11 — Serialized payload benchmark (offline replay, current 39-feature v4)', '',
       f'- Saved E2 runs analyzed: **{len(runs)}**; dataset records read: **none**; trained models modified: **none**.',
       '- Encoder/decoder actually serialize and reconstruct a well-defined **uncompressed** dense or sparse-first-layer binary format, including feature indices in BOTH formats.',
       '- Uses **final model checkpoint tensors** with each method’s **saved per-round, per-client masks**. Historical local client updates are **not saved**, so the final global model stands in for them. This is a **counterfactual offline payload benchmark**, not historical transmitted bytes.',
       '- Sparse-FC1 omits unselected `fc1.weight` columns; other tensors and mask metadata are preserved. Reconstructed missing columns are zeroed; this is not equivalent to a deployed compressed MLP unless the receiver and aggregation are adapted.',
       '- Byte values do NOT include Ethernet/IP/TLS, transport overhead, packet retries, secure aggregation, compression, optimizer state, feature-acquisition cost or IoT energy.',
       '- No end-to-end FL communication was re-run. Uplink/downlink figures are only potential payloads under this serializer; do not call them observed uplink/downlink.',
       '- Comparison is within each method’s saved masks; methods have different feature counts and models. Communication accuracy trade-off still needs an implemented run.',
       '', '| Method | Seeds | Client-rounds | Mean features | Dense bytes / client-round | Sparse bytes / client-round | Sparse saving |',
       '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in summaries:
        s.append(f"| {r['method']} | {r['seeds']} | {r['client_rounds']} | {r['mean_features']:.2f} | {r['mean_dense_bytes']:.1f} | {r['mean_sparse_bytes']:.1f} | {r['percent_saved']:.2f}% |")
    s+=['', '**Important:** Saved E2 checkpoints did not log real serialization or transport. This report measures a defined candidate codec from existing model tensors and feature masks. It closes a *payload-size* measurement gap, but E11 remains partial until the training loop actually sends/logs those bytes (or runs a faithful transport simulator), and peak RAM/energy/device timing limitations are addressed.',
       '', 'Reproduce with `measure_e11_serialized_payload.py` and the existing `ResourceMatched_RF_v4` results directory.']
    (out/'E11_SERIALIZED_PAYLOAD_REPORT.md').write_text('\n'.join(s)+'\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--runs-root',type=Path,default=Path('DMSFA_Experiments/Experiment_02/Results/ResourceMatched_RF_v4'))
    ap.add_argument('--seeds',type=int,nargs='+',default=[42,123,456,789,2026])
    ap.add_argument('--rounds',type=int,default=5)
    ap.add_argument('--output-dir',type=Path,default=Path('DMSFA_Experiments/Experiment_11/Results/SerializedPayload_v4'))
    args=ap.parse_args()
    if args.self_test:return self_test()
    if not args.runs_root.is_dir():ap.error(f'Missing existing run root: {args.runs_root}')
    runs=[];rows=[];meta=[]
    for seed in args.seeds:
        candidates=[]
        for p in args.runs_root.glob(f'seed{seed}_{args.rounds}r_*'):
            if p.is_dir() and (p/'manifest.json').exists() and (p/'mask_history.json').exists():
                cfg=json.loads((p/'manifest.json').read_text()).get('config',{})
                if int(cfg.get('seed',-1))==seed and int(cfg.get('rounds',-1))==args.rounds and cfg.get('loss','balanced')=='balanced':
                    candidates.append(p)
        if len(candidates)!=1:raise RuntimeError(f'Expected exactly one balanced seed {seed} results in {args.runs_root}, found {len(candidates)}: {candidates}')
        run=candidates[0];a,b=analyze_run(run);rows.extend(a);meta.extend(b);runs.append(str(run))
        print(f'OK seed={seed} methods={len(set(r["method"] for r in a))} records={len(a)}')
    by=defaultdict(list)
    for r in rows:by[r['method']].append(r)
    summaries=[]
    for method,group in sorted(by.items()):
        dense=sum(r['dense_payload_bytes'] for r in group)
        sparse=sum(r['sparse_payload_bytes'] for r in group)
        summaries.append(dict(method=method,seeds=len(set(r['seed'] for r in group)),client_rounds=len(group),
          mean_features=float(np.mean([r['selected_features'] for r in group])),
          mean_dense_bytes=dense/len(group),mean_sparse_bytes=sparse/len(group),
          total_dense_bytes=dense,total_sparse_bytes=sparse,total_saving_bytes=dense-sparse,
          percent_saved=100*(dense-sparse)/dense))
    out=args.output_dir
    if out.exists():raise FileExistsError(f'Refusing to overwrite prior measurement: {out}. Supply a fresh --output-dir.')
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'e11_serialized_per_client_round.csv',rows)
    write_csv(out/'e11_serialized_summary.csv',summaries)
    (out/'e11_payload_provenance.json').write_text(json.dumps(dict(protocol='explicit dense-vs-sparse-fc1 binary serializer v1',runs=runs,checkpoints=meta,
      performed_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
      test_access=False,training=False,network_access=False,
      data_scope='saved metadata/masks/global final checkpoints only',
      interpretation='counterfactual offline serialized payload sizes, NOT historical wire traffic or actual client updates'),indent=2)+'\n')
    generate_report(out,runs,rows,summaries)
    print('===== E11 SERIALIZED PAYLOAD BENCHMARK =====')
    for r in summaries:
        print(f"{r['method']}: seeds={r['seeds']}, client-rounds={r['client_rounds']}, "
              f"dense={r['mean_dense_bytes']:.1f} B, sparse={r['mean_sparse_bytes']:.1f} B, "
              f"saving={r['percent_saved']:.2f}%")
    print('REPORT:',out/'E11_SERIALIZED_PAYLOAD_REPORT.md')
    print('OFFLINE CODEC BENCHMARK ONLY — no real network traffic measured; held-out TEST untouched.')

if __name__=='__main__':main()
