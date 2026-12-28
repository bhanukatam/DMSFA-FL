#!/usr/bin/env python3
"""E6 v4 exogenous SIMULATED resource-shock study: reuses unmodified E12 v4 engine.

Four independent federated arms, identical data/splits/model seeds and ordinary
risk schedule. The ONLY exogenous intervention is multiplying every client CPU,
RAM, energy and bandwidth availability during chosen rounds (clipped to [0,1]).

Dynamic uses the original v4 E12 full selector and mask-aware aggregation.
Static uses original E12 no_dynamic code (first-round mask frozen), with a
conservative fixed minimum over the SHOCK schedule for BOTH shocked and control
arms: favorable advance knowledge, clearly declared. This keeps static frozen
masks the same between shocked and control arms in the deterministic protocol.

This is NOT a claim of physical IoT metrics, original Eq18, or true risk shocks.
HELD-OUT TEST is never loaded.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[3]
E12=PROJECT/'DMSFA_Experiments/Experiment_12/Code/run_e12_ablation.py'
CORE=PROJECT/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
if not E12.is_file() or not (CORE/'dmsfa_core.py').is_file():
    raise SystemExit('Required unchanged E12 v4 and Shared_Code missing; extract the existing original packages')

import numpy as np
import torch

ARMS=('dynamic_control','dynamic_shock','static_control','static_shock')
WEIGHTS={'cpu':.35,'memory':.25,'energy':.20,'bandwidth':.20}


def load_e12():
    spec=importlib.util.spec_from_file_location('original_e12_run',E12)
    module=importlib.util.module_from_spec(spec)
    sys.path.insert(0,str(CORE))
    spec.loader.exec_module(module)
    return module


def factor_for_round(idx, shock, start, end, factor):
    return factor if shock and start-1<=idx<=end-1 else 1.0


def scale_resource(base,factor):
    return {k:float(np.clip(float(v)*factor,0.0,1.0)) for k,v in base.items()}


def execute(args):
    if args.arm not in ARMS:raise ValueError('Invalid arm')
    if not (1<=args.shock_start<=args.shock_end<args.rounds):
        raise ValueError('Need baseline round before shock and at least one recovery round after shock')
    if not (0.<args.shock_factor<1.):raise ValueError('Shock must reduce availability, 0<factor<1')
    if args.rounds<3 or args.epochs<1 or args.candidate_trainings<2:
        raise ValueError('Need >=3 rounds, >=1 epochs, >=2 candidates')
    if args.max_clients is not None and args.max_clients<1:raise ValueError('Invalid number of clients')
    is_shock=args.arm.endswith('_shock')
    dynamic=args.arm.startswith('dynamic')
    variant='full' if dynamic else 'no_dynamic'
    e12=load_e12()
    original_resource=e12.resource_state
    original_policy=e12.ablation_policy

    def context_resource(cid, round_idx):
        base=original_resource(cid,round_idx)
        factor=factor_for_round(round_idx,is_shock,args.shock_start,args.shock_end,args.shock_factor)
        return scale_resource(base,factor)

    def identical_static_policy(variant, original, cid, round_index, run_args, costs):
        policy=original_policy(variant,original,cid,round_index,run_args,costs)
        if variant=='no_dynamic':
            # Equal, conservatively precommitted *shocked-horizon* budget for
            # BOTH static_control and static_shock. No label/validation leakage.
            policy['budget']=float(min(e12.capacity_budget(
                scale_resource(original_resource(cid,r),
                    factor_for_round(r,True,args.shock_start,args.shock_end,args.shock_factor)),
                WEIGHTS,run_args.max_features) for r in range(run_args.rounds)))
        return policy

    e12.resource_state=context_resource
    e12.ablation_policy=identical_static_policy
    run_root=Path(args.output_root)/f'shock_r{args.shock_start}to{args.shock_end}_f{round(args.shock_factor*100):02d}'/args.arm
    subdir=run_root/f'seed{args.seed}_{args.rounds}r_{args.epochs}e_balanced_cand{args.candidate_trainings}'/variant
    if (subdir/'RUN_COMPLETE.txt').exists() and args.resume:
        print(f'SKIP completed E6 {args.arm}: {subdir}',flush=True)
        return subdir
    config=argparse.Namespace(
        variant=variant,seed=args.seed,rounds=args.rounds,epochs=args.epochs,
        candidate_trainings=args.candidate_trainings,candidate_batch=args.candidate_batch,
        max_additions=16,max_swaps=2,starting_features=args.starting_features,
        min_features=args.min_features,max_features=args.max_features,
        quality_min=.5,quality_max=.7,qf_w_cost=.005,qf_w_deficit=.75,
        soft_eps_low=.01,soft_eps_high=.04,batch_size=64,learning_rate=.001,
        cert_fraction=.5,loss='balanced',data_dir=args.data_dir,
        output_root=str(run_root),device=args.device,torch_threads=args.torch_threads,
        max_clients=args.max_clients,resume=args.resume)
    print(f'E6 CONTROLLED SHOCK: {args.arm}, seed={args.seed}, {args.rounds} rounds, {args.epochs} epochs, cand={args.candidate_trainings}',flush=True)
    print(f' Simulated availability x{args.shock_factor} on rounds {args.shock_start}..{args.shock_end} in shocked arms only; risk schedule unchanged',flush=True)
    print(' E12 v4 training, selector, aggregation reused; TRAIN/selection/certification only; TEST NOT READ.',flush=True)
    e12.run(config)
    if not (subdir/'RUN_COMPLETE.txt').is_file():raise RuntimeError('Original E12 runner did not complete')
    manifest_path=subdir/'manifest.json'
    manifest=json.loads(manifest_path.read_text())
    manifest['E6_controlled_study']={
        'arm':args.arm,'shock_factor':args.shock_factor,'shock_start_round':args.shock_start,
        'shock_end_round':args.shock_end,'shock_applied':is_shock,
        'comparison_design':'Four arms: dynamic/static × exogenous resource shock/control. Deterministic E12 risk schedule unchanged.',
        'static_horizon_knowledge':'Both static arms preselect round-1 masks using future minimum shock-schedule simulated budget; same conservative masks, favorable oracle knowledge; no data leakage.',
        'resource_modification':'Original E12 resource_state multiplied for cpu/memory/energy/bandwidth together in shock rounds, clipped to [0,1].',
        'underlying_engine':'unchanged original E12 v4 full and no_dynamic; e12.resource_state and the static budget input are injected by this wrapper; model/selector/optimizer/aggregation unchanged.',
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_e12_sha256':hashlib.sha256(E12.read_bytes()).hexdigest(),
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'Simulated intervention, no physical resources, no real attack-risk estimator, no TEST, not Eq18 proof'}
    manifest_path.write_text(json.dumps(manifest,indent=2))
    print(f'E6 {args.arm} COMPLETE: {subdir}',flush=True)
    return subdir


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm',required=True,choices=ARMS)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--rounds',type=int,default=3)
    ap.add_argument('--epochs',type=int,default=2)
    ap.add_argument('--candidate-trainings',type=int,default=6)
    ap.add_argument('--candidate-batch',type=int,default=3)
    ap.add_argument('--starting-features',type=int,default=23)
    ap.add_argument('--min-features',type=int,default=6)
    ap.add_argument('--max-features',type=int,default=39)
    ap.add_argument('--shock-start',type=int,default=2)
    ap.add_argument('--shock-end',type=int,default=2)
    ap.add_argument('--shock-factor',type=float,default=.55)
    ap.add_argument('--data-dir',default=str(PROJECT/'data/processed'))
    ap.add_argument('--output-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_06/Results/ControlledShock_v4'))
    ap.add_argument('--device',choices=['auto','cpu','mps'],default='auto')
    ap.add_argument('--torch-threads',type=int,default=2)
    ap.add_argument('--max-clients',type=int,default=None,help='SMOKE ONLY, not official 10-client')
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args(argv)
    return execute(args)

if __name__=='__main__':main()
