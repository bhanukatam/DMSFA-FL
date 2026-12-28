#!/usr/bin/env python3
"""Time-boxed Q1 feasibility diagnostic, read-only wrt existing experiments.

Checks matched full-width and previously certified masks from one frozen E12 state.
TRAIN-only adaptation, local selection/certification monitoring, NO TEST access.
Not a full FedFeRe reproduction or proof of threshold infeasibility.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, platform, resource, sys, time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
CORE = PROJECT/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair'
sys.path.insert(0,str(CORE))
from dmsfa_core import (IDSMLP, seed_all, read_data, risk_state, resource_state,
                        quality_requirement, capacity_budget, feature_costs,
                        train_subset, evaluate, masked)
from run_dmsfa_fl import prepare_disjoint_validation
import numpy as np
import torch
from sklearn.metrics import recall_score

WEIGHTS={'cpu':0.35,'memory':0.25,'energy':0.20,'bandwidth':0.20}


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def rss_peak_mb():
    """Process high-water RSS (not client peak RAM, not GPU memory)."""
    r=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform=='darwin': return float(r)/1e6
    if sys.platform.startswith('linux'):return float(r)*1024/1e6
    return None


def maybe_mask(root,seed,client,d,expected_checkpoint_sha256):
    p=root/'DMSFA_Experiments/00_IEEE_Targets/Results/Eq18MultiClientOneRound_v1'/f'seed{seed}_clients0-1_e12_final_relaxed_2e_cand6'/'EQ18_MULTICLIENT_SUMMARY.json'
    if not p.is_file():return None,'no prior accepted mask summary'
    j=json.loads(p.read_text())
    if (int(j.get('seed',-1))!=seed or j.get('source')!='e12_final'
            or j.get('source_checkpoint_sha256') != expected_checkpoint_sha256):
        return None,'historical mask seed/checkpoint provenance mismatch'
    for c in j.get('clients',[]):
        if int(c.get('client_id',-1))==client and c.get('accepted'):
            inds=c.get('accepted_feature_indices',[])
            if not inds or len(set(inds))!=len(inds) or min(inds)<0 or max(inds)>=d:
                return None,'historical mask indices invalid'
            m=np.zeros(d,dtype=bool);m[inds]=True
            return m,'previously accepted mask, only for diagnostic reuse'
    return None,'no accepted mask for client'


def make_preflight(root,checkpoint):
    v4=root/'DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair/dmsfa_core.py'
    files=[root/'FedFeRe_Comparison_Trial/run_fedfere_budget_trial.py',
           root/'DMSFA_Experiments/Experiment_02/Code/run_fedfere_gru_snapshot.py',
           root/'DMSFA_Experiments/Experiment_02/Code/run_fedfere_sameprotocol.py']
    baseline=[]
    for p in files:
        if p.is_file():
            txt=p.read_text(errors='replace')
            baseline.append({'file':str(p.relative_to(root)),
                             'sha256':digest(p),
                             'uses_single_record_unsqueeze':('unsqueeze(1)' in txt),
                             'has_GRU':('nn.GRU' in txt),
                             'mentions_not_faithful':('NOT faithful' in txt or 'NOT a reproduction' in txt or 'NOT original' in txt or 'NOT temporal' in txt)})
        else: baseline.append({'file':str(p.relative_to(root)),'present':False})
    test_path=root/'data/processed/splits/test.csv'
    return {'historical_gru_baseline_source_audit':baseline,
            'faithful_original_FedFeRe_verified':False,
            'baseline_note':'Source patterns do NOT verify original-paper equivalence; existing 1-step GRU or same-MLP adaptation must remain labeled adaptation.',
            'held_out_TEST_path_exists_metadata_only':test_path.is_file(),
            'TEST_file_opened_or_hashed_by_this_script':False,
            'independent_TEST_suitable':'UNVERIFIED; earlier historical experiments accessed TEST, so provenance of a genuinely new untouched holdout is necessary.',
            'saved_E12_checkpoint_exists':checkpoint.is_file(),
            'measured_on_wire_communication':False,
            'measured_device_energy':False,
            'peak_process_rss_is_not_peak_edge_client_RAM':True,
            'v4_core_sha256':digest(v4) if v4.is_file() else None}


def run(args):
    if args.seed!=42:
        print('Non-default seed is exploratory; saved pilot masks may be missing.',flush=True)
    epochs=sorted(set(int(s) for s in args.epoch_grid.split(',')))
    ids=sorted(set(int(s) for s in args.clients.split(',')))
    if not epochs or any(n<=0 or n>30 for n in epochs) or not ids or any(c<0 or c>9 for c in ids) or len(ids)>3:
        raise ValueError('Allowed 1-3 clients in [0..9]; epochs 1..30; limit diagnostic runtime')
    if args.loss not in ('balanced','standard'):raise ValueError('Invalid loss')
    if args.device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('Requested MPS unavailable')
    device=torch.device('mps' if args.device!='cpu' and torch.backends.mps.is_available() else 'cpu')
    torch.set_num_threads(2);seed_all(args.seed)
    chk=PROJECT/'DMSFA_Experiments/Experiment_12/Results/ControlledAblation_v4'/f'seed{args.seed}_5r_3e_balanced_cand12/full/final_model.pt'
    out=PROJECT/'DMSFA_Experiments/00_IEEE_Targets/Results/RapidQualityFeasibility_v1'/args.run_name
    if out.exists():
        if args.resume and (out/'COMPLETE.txt').is_file():
            print('SKIP existing completed diagnostic:',out);return
        raise FileExistsError('Refusing to overwrite existing/incomplete run: '+str(out))
    preflight=make_preflight(PROJECT,chk)
    if not chk.is_file():
        raise FileNotFoundError('Saved E12 seed-42 full checkpoint missing: '+str(chk))
    print('30-MIN SPRINT: FROZEN E12 CHECKPOINT, FULL39 vs HISTORICAL MASK, TRAIN/VALIDATION ONLY',flush=True)
    print('No held-out TEST data read; no files in Experiment_01..12 modified.',flush=True)
    tstart=time.perf_counter()
    names,le,clients,_xg,_yg,_s=read_data(args.data_dir,args.seed,val_fraction=.20,limit_clients=None)
    del _xg,_yg,_s
    prepare_disjoint_validation(clients,args.seed,.5)
    d=len(names);nclasses=len(le.classes_)
    raw=torch.load(chk,weights_only=True,map_location='cpu')
    template=IDSMLP(d,nclasses).state_dict()
    if set(raw)!=set(template) or any(raw[k].shape!=template[k].shape for k in template):
        raise ValueError('Checkpoint incompatible with current dataset/architecture')
    state={k:v.clone() for k,v in raw.items()};costs=feature_costs(names)
    rows=[];recalls=[]
    for cid in ids:
        c=clients[cid]
        risk=risk_state(cid,0)
        target=quality_requirement(risk,.5,.7)
        budget=capacity_budget(resource_state(cid,0),WEIGHTS,d)
        historic, masknote=maybe_mask(PROJECT,args.seed,cid,d,digest(chk))
        print(f'Historical mask client={cid}: {masknote}',flush=True)
        modes=[('full39',np.ones(d,dtype=bool))]
        if historic is not None:modes.append(('prior_relaxed_accepted_mask',historic))
        for mode,mask in modes:
            cost=float(costs[mask].sum());res_ok=cost<=budget+1e-8
            print(f'client={cid} mode={mode} feat={int(mask.sum())} budget={budget:.3f} target={target:.3f} resource_ok={res_ok}',flush=True)
            for nepoch in [0]+epochs:
                if nepoch:
                    new,secs=train_subset(state,c['X_train'],c['y_train'],mask,nclasses,device,
                        nepoch,args.batch_size,args.learning_rate,args.loss,args.seed*100000+cid)
                else:new,secs=state,0.0
                select=evaluate(new,c['X_select'],c['y_select'],mask,nclasses,device)
                cert=evaluate(new,c['X_cert'],c['y_cert'],mask,nclasses,device)
                # Under this exploratory repeated-look diagnostic, certification is NOT an untouched gate.
                r={'seed':args.seed,'client':cid,'mode':mode,'epochs':nepoch,
                   'features':int(mask.sum()),'cost_proxy':cost,'budget_proxy':budget,
                   'resource_feasible':res_ok,'original_required_f1':target,
                   'selection_macro_f1':select['macro_f1'],'certification_macro_f1_exploratory':cert['macro_f1'],
                   'selection_meets_original_target':select['macro_f1']>=target,
                   'certification_meets_original_target_exploratory':cert['macro_f1']>=target,
                   'both_checks_meet_original_target_exploratory':min(select['macro_f1'],cert['macro_f1'])>=target,
                   'all_modeled_conditions_pass_exploratory':res_ok and min(select['macro_f1'],cert['macro_f1'])>=target,
                   'training_seconds':secs,'host_process_rss_highwater_mb_to_date':rss_peak_mb()}
                rows.append(r)
                print(f"  {nepoch:2} epochs sel={r['selection_macro_f1']:.5f} cert={r['certification_macro_f1_exploratory']:.5f} train_sec={secs:.2f}",flush=True)
                # Weak-class analysis only at last epoch of each mask.
                if nepoch==max(epochs):
                    model=IDSMLP(d,nclasses).to(device);model.load_state_dict(new);model.eval()
                    import torch.utils.data as tud
                    ypred=[]
                    with torch.no_grad():
                        for j in range(0,len(c['y_cert']),512):
                            xb=torch.from_numpy(masked(c['X_cert'][j:j+512],mask)).to(device)
                            ypred.extend(model(xb).argmax(1).cpu().numpy().tolist())
                    supp=np.bincount(c['y_cert'],minlength=nclasses)
                    vals=recall_score(c['y_cert'],np.asarray(ypred),labels=np.arange(nclasses),average=None,zero_division=0)
                    for k in range(nclasses):
                        if supp[k]>0:
                            recalls.append({'client':cid,'mode':mode,'epochs':nepoch,'class':str(le.classes_[k]),
                                            'cert_support':int(supp[k]),'cert_recall_exploratory':float(vals[k])})
    preflight.update({'dataset':'CICIoT2023 train/validation split only','seed':args.seed,
        'clients':ids,'training_epochs_grid':epochs,'source_checkpoint_sha256':digest(chk),
        'masked_input_dimensions':d,'global_class_inventory':nclasses,
        'host_platform':platform.platform(),'device':str(device),'end_host_process_peak_rss_mb':rss_peak_mb(),
        'elapsed_wall_seconds':time.perf_counter()-tstart,
        'report_scope':'exploratory TRAIN/validation only; repeated certification looks contaminate independence for model selection',
        'original_FedFeRe_10_percent_claim':'NOT VERIFIED',
        'physical_deployment_energy_and_traffic':'NOT MEASURED'})
    out.mkdir(parents=True,exist_ok=False)
    (out/'INCOMPLETE.txt').write_text('not citable unless COMPLETE marker exists\n')
    with (out/'LEARNING_CURVE_VALIDATION_ONLY.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (out/'PER_CLASS_RECALL_EXPLORATORY.csv').open('w',newline='') as f:
        if recalls:
            writer=csv.DictWriter(f,fieldnames=list(recalls[0]));writer.writeheader();writer.writerows(recalls)
    (out/'PROVENANCE_AND_GATES.json').write_text(json.dumps(preflight,indent=2,allow_nan=False)+'\n')
    lines=['# 30-minute SCI sprint — model-quality feasibility and publication gates','',
        '**VALIDATION-ONLY EXPLORATORY DIAGNOSTIC: NOT FINAL TEST.**','',
        '## Learning-curve results','',
        '| Client | Mask | Epochs | Features | Budget | Select F1 | Cert F1* | Eq18 quality + modeled budget? |',
        '|---:|---|---:|---:|---:|---:|---:|---|']
    for r in rows:
        lines.append(f"| {r['client']} | {r['mode']} | {r['epochs']} | {r['features']} | {r['budget_proxy']:.3f} | {r['selection_macro_f1']:.5f} | {r['certification_macro_f1_exploratory']:.5f} | {'yes (exploratory)' if r['all_modeled_conditions_pass_exploratory'] else 'no'} |")
    lines+=['','*Cert F1 is monitored repeatedly across epoch settings for diagnosis. It **must not** be used as independent final certification after choosing an epoch count based on these values.*','',
        '## Original scientific claim gates','',
        '- **Eq18 original target:** Marked passed ONLY for rows satisfying both original quality target and modeled budget on this exploratory validation data. Bounded masks are not globally minimum cost. A full39 F1 pass is insufficient if its cost exceeds the budget.',
        '- **≥10% vs original Fed-FeRe:** NOT VERIFIED. No faithful original temporal/data/protocol matched reproduction established. Do not replace with same-MLP or 1-step GRU adaptation.',
        '- **Independent TEST:** NOT RUN. Historical projects may have accessed their TEST sets; original frozen test independence is NOT CERTIFIED. Obtain an actually unseen holdout/provenance before final evaluation.',
        '- **Physical resources:** Host training seconds and process high-water RSS are recorded. These are not per-client peak edge RAM, power/energy, or transmitted network bytes.',
        '- **Protocol:** E12 final checkpoint reused after prior training on same TRAIN/validation population; candidate training is local only. Different epoch budgets are tuning diagnostics.',
        f'- **Machine:** {platform.platform()}; device {device}; wall {preflight["elapsed_wall_seconds"]:.1f} seconds; process RSS highwater {rss_peak_mb()!s} MB.',
        '','## Next scientific decision','',
        'If no resource-feasible mask reaches the original target, do not call Eq18 solved: evaluate model learning capacity or revise the research claim transparently. Further tests require frozen protocol and fresh independent evaluation.','']
    (out/'30_MIN_SPRINT_REPORT.md').write_text('\n'.join(lines))
    (out/'INCOMPLETE.txt').unlink()
    (out/'COMPLETE.txt').write_text('Complete validation-only diagnostic; NOT paper claims\n')
    print('REPORT:',out/'30_MIN_SPRINT_REPORT.md')
    print('CHECKPOINT unchanged:',chk)
    print('TEST untouched; original E1-E12 results untouched.')


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--clients',default='0,1')
    p.add_argument('--epoch-grid',default='3,9,18')
    p.add_argument('--loss',default='balanced')
    p.add_argument('--device',choices=['auto','cpu','mps'],default='auto')
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--learning-rate',type=float,default=.001)
    p.add_argument('--data-dir',default=str(PROJECT/'data/processed'))
    p.add_argument('--run-name',default='seed42_clients01_e3-9-18_frozenE12')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if not (a.run_name and len(a.run_name)<96 and all(x.isalnum() or x in '-_' for x in a.run_name)):
        p.error('Use safe run-name composed of letters/numbers/_/-')
    run(a)
if __name__=='__main__':cli()
