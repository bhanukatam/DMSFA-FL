#!/usr/bin/env python3
"""Two-client, sequential multi-round Eq18 gate/aggregation pilot (VALIDATION ONLY).

This is a SEPARATE research prototype, NOT a revision of E1–E12 results.
Uses shared E12-style 10-client TRAIN-only scaler and disjoint selection/certification
subsets; revisits those subsets in successive rounds (NOT an independent TEST).
Checks that every round begins from preceding aggregate and that zero accepted
clients leave global state bitwise unchanged. Never reads held-out TEST.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, re, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from run_eq18_multiclient_one_round import one_client, digest_state
from run_eq18_single_client_integration import prepare, sha256, mask_aware_aggregate

VERSION = '1.0.0'


def clone_state(state):
    return {k: v.detach().cpu().clone() for k, v in state.items()}


def config(args):
    keys = [
        'seed', 'client_ids', 'round_index', 'rounds', 'state_source', 'epochs',
        'candidate_trainings', 'candidate_batch', 'starting_features', 'max_additions',
        'max_swaps', 'min_features', 'max_features', 'quality_min', 'quality_max',
        'batch_size', 'learning_rate', 'cert_fraction', 'loss', 'data_dir',
        'device', 'torch_threads', 'full_reference',
    ]
    return {k: getattr(args, k) for k in keys}


def safe_start(args):
    if not (1 <= args.rounds <= 6):
        raise ValueError('Pilot limited to 1–6 rounds; not a full FL benchmark')
    if args.round_index < 0 or args.round_index + args.rounds > 30:
        raise ValueError('Invalid round index/horizon')
    ids = [int(s.strip()) for s in args.client_ids.split(',')]
    if len(ids) == 0 or len(ids) > 10 or min(ids) < 0 or len(ids) != len(set(ids)):
        raise ValueError('Choose 1–10 unique nonnegative client IDs')
    if not re.fullmatch(r'[A-Za-z0-9_-]{3,90}', args.run_name):
        raise ValueError('Unsafe --run-name')
    if args.state_source == 'e12_final' and args.seed != 42:
        # Other E12 checkpoints may exist, but this diagnostic is deliberately seeded.
        print('NOTICE: non-42 E12 warm start requested; checkpoint existence is validated by prepare()')
    out = Path(args.output_root) / args.run_name
    marker = out / 'RUN_COMPLETE.txt'
    if marker.exists():
        if not args.resume:
            raise FileExistsError(f'Completed run already exists: {out}')
        summary = out / 'EQ18_MULTIRound_SUMMARY.json'
        if not summary.exists():
            raise ValueError(f'Incomplete manifest for completed run: {out}')
        old = json.loads(summary.read_text())
        if old.get('config') != config(args):
            raise ValueError('Refusing unsafe --resume: saved run configuration differs')
        if old.get('source_checkpoint'):
            actual = sha256(old['source_checkpoint'])
            if actual != old.get('source_checkpoint_sha256'):
                raise ValueError('Refusing unsafe --resume: source checkpoint changed')
        print('SKIP existing exact-config completed pilot:', out)
        return ids, out, True
    if out.exists():
        raise FileExistsError(f'Existing incomplete output, refusing to overwrite: {out}')
    return ids, out, False


def run(args):
    ids, out, skip = safe_start(args)
    if skip:
        return
    original_round_index = args.round_index
    run_config = config(args)
    args.client_id = ids[0]
    names, encoder, clients, _client, device, costs, _rank, _res, _risk, _budget, _target, initial, checkpoint = prepare(args)
    if max(ids) >= len(clients):
        raise ValueError('Client ID out of bounds for dataset')
    state = clone_state(initial)
    source_hash = sha256(checkpoint) if checkpoint else None
    start_hash = digest_state(state)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'RUN_INCOMPLETE.txt').write_text('Incomplete; not eligible for scientific reporting\n')
    round_rows = []
    client_rows = []
    beginning = time.perf_counter()
    print(f'EQ18 MULTIROUND: seed={args.seed}, ids={ids}, rounds={args.rounds}, source={args.state_source}, device={device}', flush=True)
    print(f'Quality range [{args.quality_min}, {args.quality_max}]; TEST never opened; baseline E1–E12 unchanged.', flush=True)

    for step in range(args.rounds):
        round_index = original_round_index + step
        args.round_index = round_index
        previous = clone_state(state)
        before_hash = digest_state(previous)
        accepted_states, accepted_masks, accepted_weights, rows = [], [], [], []
        t_round = time.perf_counter()
        for cid in ids:
            row, m, s, w = one_client(args, cid, clients[cid], previous,
                                       len(encoder.classes_), device, costs, len(names))
            row = dict(row)
            row['round'] = round_index + 1
            row['global_before_sha256'] = before_hash
            if m is not None:
                accepted_states.append(s)
                accepted_masks.append(m)
                accepted_weights.append(w)
            rows.append(row)
            client_rows.append(row)
            selection = row['selection_quality']
            certify = row['certification_quality']
            print(f'  round={round_index+1} cid={cid} risk={row["risk"]:.3f} '
                  f'target={row["required_quality"]:.5f} '
                  f'sel={selection} cert={certify} accepted={row["accepted"]}', flush=True)
        if digest_state(previous) != before_hash:
            raise AssertionError('Frozen round global mutated during client training')
        if len(accepted_states) == 0:
            state = clone_state(previous)
            action = 'no_eligible_clients_global_unchanged'
        else:
            state = clone_state(mask_aware_aggregate(accepted_states, accepted_weights,
                                                      accepted_masks, previous))
            action = 'mask_aware_aggregate_accepted_only'
            union = np.any(np.stack(accepted_masks), axis=0)
            for j in np.flatnonzero(~union):
                if not torch.equal(state['fc1.weight'][:, j], previous['fc1.weight'][:, j]):
                    raise AssertionError('Mask-aware aggregator changed unselected FC1 column')
        after_hash = digest_state(state)
        if not accepted_states and before_hash != after_hash:
            raise AssertionError('No eligible clients must leave global EXACTLY unchanged')
        if len(rows) != len(ids) or sum(bool(r['accepted']) for r in rows) != len(accepted_states):
            raise AssertionError('Incorrect accepted/rejected client accounting')
        round_row = {
            'round': round_index + 1,
            'n_selected_clients': len(ids),
            'n_accepted': len(accepted_states),
            'n_rejected': len(ids) - len(accepted_states),
            'total_candidate_trainings': sum(r['candidate_trainings'] for r in rows),
            'aggregation_action': action,
            'global_before_sha256': before_hash,
            'global_after_sha256': after_hash,
            'seconds': round(time.perf_counter() - t_round, 6),
            'unchanged_global': before_hash == after_hash,
        }
        round_rows.append(round_row)
        torch.save(state, out / f'ROUND_{step+1:02}_GLOBAL_STATE.pt')
        print(f'ROUND {round_index+1} ACCEPTED={len(accepted_states)}/{len(ids)} '
              f'GLOBAL_CHANGED={before_hash != after_hash} ACTION={action}', flush=True)

    if len(round_rows)>1:
        for prev, nxt in zip(round_rows[:-1], round_rows[1:]):
            if nxt['global_before_sha256'] != prev['global_after_sha256']:
                raise AssertionError('Round-to-round global state continuity broken')
    if digest_state(state) != round_rows[-1]['global_after_sha256']:
        raise AssertionError('Final global hash does not match last round')

    args.round_index = original_round_index
    meta = {
        'study': 'sequential multi-round Eq18 feasible-first implementation pilot; validation only',
        'version': VERSION,
        'config': run_config,
        'initial_global_sha256': start_hash,
        'source_checkpoint': str(checkpoint) if checkpoint else None,
        'source_checkpoint_sha256': source_hash,
        'final_global_sha256': digest_state(state),
        'features_total': len(names),
        'classes_total': len(encoder.classes_),
        'device_used': str(device),
        'client_ids': ids,
        'duration_seconds': time.perf_counter() - beginning,
        'n_rounds': len(round_rows),
        'n_accepted_total': sum(r['n_accepted'] for r in round_rows),
        'n_rejected_total': sum(r['n_rejected'] for r in round_rows),
        'rounds': round_rows,
        'clients': client_rows,
        'code_sha256': {
            'multiround_runner': sha256(__file__),
            'one_round_runner': sha256(HERE/'run_eq18_multiclient_one_round.py'),
            'single_client_runner': sha256(HERE/'run_eq18_single_client_integration.py'),
            'selector': sha256(HERE/'eq18_constrained_selector_v1.py'),
        },
        'limitations': [
            'No independent held-out TEST evaluation. Repeated certification split across rounds may bias adaptive choices.',
            'Pretrained E12 final checkpoint uses same dataset; warm start is retrospective/counterfactual.',
            'Bounded search with six candidate trainings does not establish global optimum or infeasibility.',
            'Relaxed quality policy is for diagnostic purposes and does not satisfy original manuscript quality thresholds.',
            'A strict zero-eligible-client round leaves global state unchanged; no unreported bootstrap relaxation.',
            'Simulated feature cost, risk, and resource budgets are not physical client measurements.',
            'This is a two-client pilot, not the official full E1–E12 experiment or faithful Fed-FeRe comparison.',
        ],
    }
    (out/'EQ18_MULTIRound_SUMMARY.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')
    with (out/'EQ18_MULTIRound_ROUNDS.csv').open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(round_rows[0].keys()))
        w.writeheader(); w.writerows(round_rows)
    client_cols = ['round','client_id','risk','required_quality','modeled_budget','selection_status',
                   'selection_quality','certification_status','certification_quality','accepted',
                   'candidate_trainings','accepted_feature_count','selected_cost','resource_feasible']
    with (out/'EQ18_MULTIRound_CLIENTS.csv').open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=client_cols, extrasaction='ignore')
        w.writeheader(); w.writerows(client_rows)
    torch.save(state, out/'EQ18_FINAL_GLOBAL_STATE.pt')
    lines = [
        '# Eq. 18 — sequential federated two-client/multi-round prototype (VALIDATION ONLY)', '',
        f'- Seed: **{args.seed}**; clients: **{ids}**; rounds: **{len(round_rows)}**; initial state: **{args.state_source}**.',
        f'- Quality policy: **[{args.quality_min}, {args.quality_max}]**; per-client target is risk dependent.',
        f'- Total accepted client-rounds: **{meta["n_accepted_total"]}/{len(client_rows)}**.',
        f'- Last global differs from initial: **{start_hash != digest_state(state)}**.',
        '',
        '| Round | Accepted | Rejected | Candidate retrainings | Global changed | Aggregation action |',
        '|---:|---:|---:|---:|---|---|',
    ]
    for rr in round_rows:
        lines.append(f'| {rr["round"]} | {rr["n_accepted"]} | {rr["n_rejected"]} | '
                     f'{rr["total_candidate_trainings"]} | {"yes" if not rr["unchanged_global"] else "no"} | '
                     f'`{rr["aggregation_action"]}` |')
    lines += ['', '## Per-client quality and certification', '',
              '| Round | Client | Risk | Required F1 | Selection F1 | Certification F1 | Accepted | Selected cost |',
              '|---:|---:|---:|---:|---:|---:|---|---:|']
    fmt = lambda x: '—' if x is None else f'{x:.5f}'
    for c in client_rows:
        lines.append(f'| {c["round"]} | {c["client_id"]} | {c["risk"]:.3f} | '
                     f'{c["required_quality"]:.5f} | {fmt(c["selection_quality"])} | '
                     f'{fmt(c["certification_quality"])} | {"yes" if c["accepted"] else "no"} | '
                     f'{fmt(c["selected_cost"])} |')
    lines += ['', '## Interpretation safeguards', '',
              '- Only clients passing independent certification enter each round’s aggregation.',
              '- The next round starts from the preceding aggregated state. When no client qualifies, global state is bitwise unchanged.',
              '- Selection and certification portions are disjoint **within a client**, but certification is reused across rounds; this is not a clean final test.',
              '- Original E1–E12 results unchanged. No held-out TEST opened. Model/risk/resources use CICIoT2023 and modeled device proxies.',
              '- E12 warm-start and relaxed thresholds cannot establish original Eq. 18 feasibility or the Fed-FeRe +10% objective.',
              '- This is a bounded, limited-client integration pilot and does not prove minimum feature cost.', '']
    (out/'EQ18_MULTIRound_REPORT.md').write_text('\n'.join(lines))
    (out/'RUN_INCOMPLETE.txt').unlink()
    (out/'RUN_COMPLETE.txt').write_text('Sequential multi-round Eq18 pilot completed; VALIDATION ONLY\n')
    print('REPORT:', out/'EQ18_MULTIRound_REPORT.md')


def cli():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--client-ids', default='0,1')
    ap.add_argument('--round-index', type=int, default=0)
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--state-source', choices=['fresh','e12_final'], default='e12_final')
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--candidate-trainings', type=int, default=6)
    ap.add_argument('--candidate-batch', type=int, default=3)
    ap.add_argument('--starting-features', type=int, default=23)
    ap.add_argument('--max-additions', type=int, default=16)
    ap.add_argument('--max-swaps', type=int, default=2)
    ap.add_argument('--min-features', type=int, default=6)
    ap.add_argument('--max-features', type=int, default=39)
    ap.add_argument('--quality-min', type=float, default=.4)
    ap.add_argument('--quality-max', type=float, default=.6)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--learning-rate', type=float, default=.001)
    ap.add_argument('--cert-fraction', type=float, default=.5)
    ap.add_argument('--loss', choices=['standard','balanced'], default='balanced')
    ap.add_argument('--data-dir', default=str(PROJECT/'data/processed'))
    ap.add_argument('--output-root', default=str(PROJECT/'DMSFA_Experiments/00_IEEE_Targets/Results/Eq18MultiRound_v1'))
    ap.add_argument('--run-name', default='seed42_clients0-1_relaxed_2rounds_2e_cand6')
    ap.add_argument('--device', choices=['auto','mps','cpu'], default='auto')
    ap.add_argument('--torch-threads', type=int, default=2)
    ap.add_argument('--no-full-reference', dest='full_reference', action='store_false')
    ap.add_argument('--resume', action='store_true')
    ap.set_defaults(full_reference=False)
    args=ap.parse_args()
    run(args)


if __name__ == '__main__':
    cli()
