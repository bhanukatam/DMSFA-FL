#!/usr/bin/env python3
"""Separate E7 34-class focal-loss training pilot using unchanged E7 FL and selector.

This is NOT the original v4 result. Supports matched balanced vs focal, DMSFA
vs full FedAvg. TEST never loaded by the underlying original E7 runner.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import run_e7_binary_multiclass_v4 as original
import run_e12_ablation as e12
from dmsfa_core import IDSMLP, class_weights, masked

ROOT = Path(__file__).resolve().parents[3]
THIS_FILE = Path(__file__).resolve()

class TrainOnlyFocal(nn.Module):
    """Train-only sqrt-inverse weighted focal CE, same client weights as v4.

    Gamma=0 exactly equals weighted CrossEntropyLoss's weighted reduction.
    """
    def __init__(self, weights: torch.Tensor, gamma: float):
        super().__init__()
        if gamma < 0 or not np.isfinite(gamma):
            raise ValueError('gamma must be nonnegative finite')
        self.register_buffer('weights', weights.detach().clone().float())
        self.gamma = float(gamma)

    def forward(self, logits, labels):
        ce = F.cross_entropy(logits, labels, reduction='none')
        pt = torch.exp(-ce).clamp(0, 1)
        w = self.weights[labels]
        return (w * (1-pt).pow(self.gamma) * ce).sum() / w.sum().clamp_min(1e-12)


def train_subset_focal(state, X, y, mask, classes, device, epochs=3,
                       batch_size=64, lr=.001, loss='focal', seed=42):
    """Match original E7 local optimizer and sample ordering, change only loss."""
    if loss != 'focal':
        raise ValueError(f'Expected focal, received {loss}')
    import time
    model = IDSMLP(X.shape[1], classes).to(device)
    model.load_state_dict(state)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    weights = torch.tensor(class_weights(y, classes), device=device)
    criterion = TrainOnlyFocal(weights, gamma=2.0)
    gen = torch.Generator().manual_seed(int(seed))
    data = TensorDataset(torch.from_numpy(masked(X, mask)),
                         torch.from_numpy(np.asarray(y, dtype=np.int64)))
    loader = DataLoader(data, batch_size=batch_size, shuffle=True, generator=gen)
    model.train()
    start = time.perf_counter()
    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(device); yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            criterion(model(xb), yb).backward()
            optimizer.step()
    if device.type == 'mps':
        torch.mps.synchronize()
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()},time.perf_counter()-start


def argnames():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--loss', choices=('balanced','focal'), required=True)
    p.add_argument('--method', choices=('dmsfa','full_fedavg'), required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--candidate-trainings', type=int, default=6)
    p.add_argument('--clients', type=int, default=10)
    p.add_argument('--data-dir', default=str(ROOT/'data/processed'))
    p.add_argument('--device', choices=('auto','cpu','mps'), default='auto')
    p.add_argument('--output-root', default=str(ROOT/'DMSFA_Experiments/Experiment_07/Results/FocalTrainingPilot_v1'))
    p.add_argument('--resume', action='store_true')
    return p


def run(args):
    if args.rounds<1 or args.epochs<1 or args.candidate_trainings<2 or args.clients<2:
        raise ValueError('Invalid run dimensions')
    # Separate results namespaces by training loss so the original E7 files are untouched.
    newargs=argparse.Namespace(
        task='multiclass',method=args.method,seed=args.seed,rounds=args.rounds,
        epochs=args.epochs,candidate_trainings=args.candidate_trainings,
        candidate_batch=3,max_additions=16,max_swaps=2,starting_features=23,
        min_features=6,max_features=39,quality_min=.5,quality_max=.7,
        qf_w_cost=.005,qf_w_deficit=.75,soft_eps_low=.01,soft_eps_high=.04,
        batch_size=64,learning_rate=.001,cert_fraction=.5,loss=args.loss,
        clients=args.clients,data_dir=str(args.data_dir),
        output_root=str(Path(args.output_root)/args.loss),device=args.device,
        torch_threads=2,resume=args.resume)
    dest=(Path(newargs.output_root)/f'seed{args.seed}_{args.rounds}r_{args.epochs}e_cand{args.candidate_trainings}_clients{args.clients}'/'multiclass'/args.method)
    verification=dest/'FOCAL_PILOT_PROVENANCE.json'
    expected={'enhancement_sha256':hashlib.sha256(THIS_FILE.read_bytes()).hexdigest(),
              'original_e7_sha256':original.sha_file(Path(original.__file__)),
              'original_e12_sha256':original.sha_file(Path(e12.__file__)),
              'loss':args.loss,'method':args.method,'seed':args.seed,
              'rounds':args.rounds,'epochs':args.epochs,'candidate_trainings':args.candidate_trainings,'clients':args.clients,
              'gamma':2.0 if args.loss=='focal' else None}
    if (dest/'RUN_COMPLETE.txt').exists():
        if not args.resume:raise FileExistsError(dest)
        if not verification.exists() or json.loads(verification.read_text()) != expected:
            raise ValueError('Existing result has mismatched or absent enhancement provenance')
        man=json.loads((dest/'manifest.json').read_text())
        if any(man['config'].get(k)!=getattr(newargs,k) for k in ('loss','method','rounds','epochs','candidate_trainings','seed','clients')):
            raise ValueError('Existing native run manifest does not match requested configuration')
        print('REUSE exact matching completed arm:',dest,flush=True)
        return dest
    original_func_e7=original.train_subset
    original_func_e12=e12.train_subset
    try:
        if args.loss=='focal':
            original.train_subset=train_subset_focal
            e12.train_subset=train_subset_focal
        out=original.run(newargs)
        if out!=dest:
            raise RuntimeError('Unexpected output folder')
        verification.write_text(json.dumps(expected,indent=2)+'\n')
        print('NEW FOCAL PILOT PROVENANCE:',verification,flush=True)
        return out
    finally:
        original.train_subset=original_func_e7
        e12.train_subset=original_func_e12


def main(argv=None):
    return run(argnames().parse_args(argv))

if __name__=='__main__':main()
