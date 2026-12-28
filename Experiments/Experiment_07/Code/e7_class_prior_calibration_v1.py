#!/usr/bin/env python3
"""E7 multiclass: paired, saved-model, TRAIN-derived log-prior bias calibration.

Tuning uses client LOCAL certification rows (already used for E7 monitoring),
not global validation. Therefore local certification is NOT an independent
outcome after fitting this calibration. The existing global validation is
used exactly once per predeclared selected method for external diagnostic.
TEST is never loaded. This adds a new postprocessing method; it does not
retroactively alter published DMSFA v4 or Eq18 claims.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, accuracy_score

PROJECT = Path(__file__).resolve().parents[3]
E7_DIR=PROJECT/'DMSFA_Experiments/Experiment_07/Code'
sys.path.insert(0,str(E7_DIR))
import run_e7_binary_multiclass_v4 as e7

GRID=(0.,0.10,0.20,0.35,0.50,0.75,1.0,1.25,1.50)
SEEDS=(42,123,456,789,2026)
METHODS=('dmsfa','full_fedavg')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

def setup(args):
    root=Path(args.e7_root)
    tag=f'seed{args.seed}_5r_3e_cand12_clients10'
    folders={k:root/tag/'multiclass'/k for k in METHODS}
    manifests={}
    for name,path in folders.items():
        for required in ('RUN_COMPLETE.txt','summary.json','manifest.json','final_model.pt','mask_history.json'):
            if not (path/required).is_file():
                raise FileNotFoundError(f'Completed original E7 {name} seed {args.seed} missing {path/required}. Do NOT rerun original E7 automatically.')
        man=json.loads((path/'manifest.json').read_text());s=json.loads((path/'summary.json').read_text())
        expected={'seed':args.seed,'rounds':5,'epochs':3,'candidate_trainings':12,'clients':10,'task':'multiclass','method':name}
        for k,v in expected.items():
            if man.get('config',{}).get(k)!=v:
                raise ValueError(f'{name} E7 original protocol mismatch {k}: {man.get("config",{}).get(k)} != {v}')
        if not s.get('complete') or not s.get('no_test_access'):raise ValueError('Source E7 run not complete/no-TEST verified')
        manifests[name]=(man,s)
    a,b=(manifests[k][0] for k in METHODS)
    for k in ('source_sha256','labels','shared_input_hidden_init_sha256','original_multiclass_labels'):
        if a.get(k)!=b.get(k):raise ValueError(f'Original matched pair differs on {k}')
    if a['config'].get('cert_fraction') != 0.5:raise ValueError('Expected E7 local certification fraction=0.5')
    return folders,manifests

@torch.inference_mode()
def logits_for(model,x,mask,dev,bs=4096):
    arr=[]
    for start in range(0,len(x),bs):
        xb=torch.from_numpy(e7.masked(x[start:start+bs],mask)).to(dev)
        arr.append(model(xb).float().cpu().numpy())
    return np.concatenate(arr,axis=0)

def masks_of(folder,nclient,d):
    hist=json.loads((folder/'mask_history.json').read_text())
    latest=[h for h in hist if int(h['round'])==5]
    if len(latest)!=nclient:raise ValueError(f'Wrong final-round mask count {len(latest)}')
    by={}
    for row in latest:
        cid=int(row['client'])
        if cid in by:raise ValueError('Duplicate client mask in E7')
        idx=np.asarray(row['indices'],dtype=int)
        if len(set(idx.tolist()))!=len(idx) or any(j<0 or j>=d for j in idx):raise ValueError('Bad client feature mask')
        mask=np.zeros(d,dtype=bool);mask[idx]=True
        if mask.sum()==0:raise ValueError('Empty client mask')
        by[cid]=mask
    if set(by)!=set(range(nclient)):raise ValueError('Missing final-round client mask')
    return [by[i] for i in range(nclient)]

def tune_tau(cal_logits,cal_y,log_prior,classes):
    if cal_logits.ndim!=2 or cal_logits.shape[1]!=classes:raise ValueError('Wrong calibrator logits')
    if len(cal_y)!=len(cal_logits) or len(cal_y)<10:raise ValueError('Empty calibrator')
    candidates=[]
    for tau in GRID:
        pred=(cal_logits-tau*log_prior[None,:]).argmax(axis=1)
        score=float(f1_score(cal_y,pred,labels=np.arange(classes),average='macro',zero_division=0))
        candidates.append((float(tau),score))
    # Stable deterministic preference for smaller correction on ties
    chosen=sorted(candidates,key=lambda row:(-row[1],row[0]))[0]
    return chosen[0], candidates

def run(args):
    if args.seed not in SEEDS:raise ValueError('Unexpected E7 seed')
    folders,manifests=setup(args)
    out=Path(args.output_root)/f'seed{args.seed}_matched_originalE7_5r3e12c'
    config={'seed':args.seed,'source_root':str(Path(args.e7_root).resolve()),'grid':GRID,
            'source_models':{k:sha(folders[k]/'final_model.pt') for k in METHODS},
            'source_masks':{k:sha(folders[k]/'mask_history.json') for k in METHODS},
            'protocol':'saved E7 5r3e12cand; TRAIN local certification calibration; global validation report only'}
    if out.exists():
        if args.resume and (out/'RUN_COMPLETE.txt').is_file():
            prior=json.loads((out/'provenance.json').read_text())
            if prior!=json.loads(json.dumps(config)):
                raise ValueError('Completed calibration has different source model/mask/protocol; refuse resume')
            print('REUSE completed E7 calibration:',out,flush=True);return out
        raise FileExistsError(f'Existing calibration folder, refusing overwrite {out}')
    # Check model hashes before creating a result directory.
    names,original,labels,benign_id,clients,Xv,yv,sig=e7.prepare_task(args.data_dir,args.seed,'multiclass',10,.5)
    if len(names)!=39 or len(labels)!=34 or len(clients)!=10:raise ValueError('Dataset is not matching E7 original 39/34/10 setup')
    for name in METHODS:
        if manifests[name][0]['source_sha256']!=sig:raise ValueError(f'Source TRAIN/scaler/labels differ from saved E7 original {name}')
    dev=torch.device('mps' if args.device in ('auto','mps') and torch.backends.mps.is_available() else 'cpu')
    if args.device=='mps' and dev.type!='mps':raise RuntimeError('Requested MPS unavailable')
    torch.set_num_threads(args.threads)
    ytrain=np.concatenate([c['y_train'] for c in clients]);class_counts=np.bincount(ytrain,minlength=len(labels))
    if np.any(class_counts==0):raise ValueError('One source class completely absent from TRAIN')
    prior=class_counts/class_counts.sum()
    log_prior=np.log(prior).astype(np.float32)
    out.mkdir(parents=True,exist_ok=False)
    (out/'RUN_INCOMPLETE.txt').write_text('Not ready for scientific reporting\n')
    (out/'provenance.json').write_text(json.dumps(config,indent=2))
    records=[];per_class=[];t0=time.perf_counter()
    for method in METHODS:
        source=folders[method]
        model=e7.IDSMLP(39,len(labels)).to(dev)
        # CPU-saved trained model state from original completed E7 run only.
        state=torch.load(source/'final_model.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(state,strict=True);model.eval()
        masks=masks_of(source,10,39) if method=='dmsfa' else [np.ones(39,dtype=bool) for _ in clients]
        local_logits=[];local_y=[]
        for cid,c in enumerate(clients):
            local_logits.append(logits_for(model,c['X_cert'],masks[cid],dev))
            local_y.append(c['y_cert'])
        all_logits=np.concatenate(local_logits)
        all_y=np.concatenate(local_y)
        tau,candidates=tune_tau(all_logits,all_y,log_prior,len(labels))
        # No global validation predictions are inspected when selecting tau.
        # Evaluate external global validation only after tau has been frozen.
        per_mask_raw=[];per_mask_new=[];raw_acc=[];new_acc=[]
        for cid,mask in enumerate(masks):
            gl=logits_for(model,Xv,mask,dev)
            raw=gl.argmax(axis=1);cal=(gl-tau*log_prior[None,:]).argmax(axis=1)
            per_mask_raw.append(float(f1_score(yv,raw,labels=np.arange(len(labels)),average='macro',zero_division=0)))
            per_mask_new.append(float(f1_score(yv,cal,labels=np.arange(len(labels)),average='macro',zero_division=0)))
            raw_acc.append(float(accuracy_score(yv,raw)));new_acc.append(float(accuracy_score(yv,cal)))
        observed=float(np.mean(per_mask_raw))
        historical=float(manifests[method][1]['mean_global_val_mask_macro_f1'])
        if abs(observed-historical)>1e-5:
            raise ValueError(f'Original E7 baseline reproduction mismatch {method}: new {observed} stored {historical}')
        record={'seed':args.seed,'method':method,'chosen_tau':tau,'local_calib_f1_no_adjustment':candidates[0][1],
                'local_calib_f1_selected':dict(candidates)[tau],
                'original_E7_global_val_macro_f1':historical,'recomputed_unadjusted_macro_f1':observed,
                'calibrated_global_val_macro_f1':float(np.mean(per_mask_new)),
                'delta_global_val_macro_f1':float(np.mean(per_mask_new)-observed),
                'original_E7_global_val_accuracy':float(np.mean(raw_acc)),
                'calibrated_global_val_accuracy':float(np.mean(new_acc)),
                'mean_selected_features':float(np.mean([m.sum() for m in masks])),
                'candidate_grid':candidates}
        records.append(record)
        print(f"E7 {method} seed={args.seed}: tau={tau:.2f}, base={observed:.5f}, calibrated={np.mean(per_mask_new):.5f}, mean selected features={record['mean_selected_features']:.2f}",flush=True)
    d,f=records
    target=1.05*max(d['original_E7_global_val_macro_f1'],f['calibrated_global_val_macro_f1'],f['original_E7_global_val_macro_f1'])
    comparison={'seed':args.seed,'dmsfa_calibrated':d['calibrated_global_val_macro_f1'],
                'fedavg_calibrated':f['calibrated_global_val_macro_f1'],
                'fedavg_original':f['original_E7_global_val_macro_f1'],
                'target_5pct_over_strongest_full_feature_fedavg':target,
                'met_5pct_target_this_seed':bool(d['calibrated_global_val_macro_f1']>=target),
                'relative_gain_vs_fedavg_calibrated_pct':100*(d['calibrated_global_val_macro_f1']/f['calibrated_global_val_macro_f1']-1),
                'elapsed_seconds':time.perf_counter()-t0}
    payload={'records':records,'comparison':comparison,'status':'one-seed exploratory validation-only postprocessing; NOT original v4 or TEST'}
    (out/'result.json').write_text(json.dumps(payload,indent=2))
    pd.DataFrame([{k:v for k,v in r.items() if k!='candidate_grid'} for r in records]).to_csv(out/'method_results.csv',index=False)
    lines=['# E7 multiclass saved-model prior-logit calibration — VALIDATION ONLY','',
      '**New exploratory classifier postprocessing; does not change E7 original training, features, Figure 1 or Eq18.**','',
      f'- Seed: `{args.seed}`; original E7 5r/3e/12 candidates/10 clients; source verified: both arms.',
      '- Tau selected on pooled client-local CERTIFICATION splits only (already used in original E7 monitoring). This is calibration/tuning data and cannot be called independent after this step.',
      '- Final global validation is used for reporting only; no tau or mask is selected on it by this script. It has been analyzed historically, hence no untouched TEST claim.',
      '- Both DMSFA and FedAvg receive identical class-frequency correction opportunities; each tau is tuned separately on its own local calibration logits.',
      '- Score is unweighted mean of each client-mask global-validation Macro-F1, *not* union-mask F1.',
      '- DMSFA masks and full-feature FedAvg weights are exactly the previously saved original E7 results. No extra federated training.',
      '', '| Method | Tau | Original F1 | Calibrated F1 | Δ F1 | Features |', '|---|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append(f"| {r['method']} | {r['chosen_tau']:.2f} | {r['original_E7_global_val_macro_f1']:.5f} | {r['calibrated_global_val_macro_f1']:.5f} | {r['delta_global_val_macro_f1']:+.5f} | {r['mean_selected_features']:.2f} |")
    lines.extend(['',f"- Relative gain against calibrated FedAvg: **{comparison['relative_gain_vs_fedavg_calibrated_pct']:+.2f}%**.",
      f"- Predeclared +5% threshold over the strongest original/calibrated FedAvg: **{target:.5f} Macro-F1**.",
      f"- Met +5% target on this seed: **{comparison['met_5pct_target_this_seed']}**.",
      '- Even if a one-seed target passes, this is not a verified five-seed result. A five-seed paired, matched comparison and a final fresh TEST remain necessary.',
      '- This does NOT establish 5% superiority in every original experiment, original Eq18 quality guarantees or faithful Fed-FeRe reproduction.',
      ''])
    (out/'E7_CALIBRATION_REPORT.md').write_text('\n'.join(lines))
    (out/'RUN_INCOMPLETE.txt').unlink();(out/'RUN_COMPLETE.txt').write_text('Saved-model exploratory calibration complete. No TEST read.\n')
    print(f"TARGET +5% vs strongest FedAvg={target:.5f}; met={comparison['met_5pct_target_this_seed']}; REPORT={out/'E7_CALIBRATION_REPORT.md'}",flush=True)
    return out

def aggregate(root,seeds):
    root=Path(root);rows=[]
    for seed in seeds:
        p=root/f'seed{seed}_matched_originalE7_5r3e12c'
        if not (p/'RUN_COMPLETE.txt').exists():raise FileNotFoundError(f'Missing completed seed {seed}: {p}')
        obj=json.loads((p/'result.json').read_text())
        if {x['method'] for x in obj['records']} != set(METHODS):raise ValueError('Incomplete matched methods')
        d,f=obj['records'];c=obj['comparison']
        if d['seed']!=seed or f['seed']!=seed:raise ValueError('Invalid paired seed')
        rows.append({'seed':seed,'dmsfa_calibrated':d['calibrated_global_val_macro_f1'],
          'fedavg_calibrated':f['calibrated_global_val_macro_f1'],
          'dmsfa_original':d['original_E7_global_val_macro_f1'],
          'fedavg_original':f['original_E7_global_val_macro_f1'],
          'dmsfa_mean_features':d['mean_selected_features'],
          'diff_calibrated':d['calibrated_global_val_macro_f1']-f['calibrated_global_val_macro_f1'],
          'relative_gain_pct':c['relative_gain_vs_fedavg_calibrated_pct'],
          'met_5pct_this_seed':c['met_5pct_target_this_seed']})
    df=pd.DataFrame(rows).sort_values('seed')
    output=root/'Aggregate_5Seeds';output.mkdir(exist_ok=True,parents=True)
    df.to_csv(output/'E7_CALIBRATION_PAIRED_5SEEDS.csv',index=False)
    n=len(df)
    from scipy.stats import t
    differences=df.diff_calibrated.to_numpy()
    ci='not estimable'
    if n>=2:
        se=differences.std(ddof=1)/np.sqrt(n)
        ci=f'[{differences.mean()-t.ppf(.975,n-1)*se:+.5f}, {differences.mean()+t.ppf(.975,n-1)*se:+.5f}]'
    mean_d=df.dmsfa_calibrated.mean();mean_f=df.fedavg_calibrated.mean()
    pass5=mean_d>=1.05*max(mean_f,df.fedavg_original.mean())
    lines=['# E7 calibration — matched saved-model five-seed study','',f'- Matched seeds: {list(df.seed)} ({n}/5).',
           '- Both methods separately calibrated using only client-local CERT rows; common global validation used for final scoring.',
           '- Not independent final TEST; original E7 models unchanged; correction is a new exploratory postprocessing component.','',
           '| Method | Mean original Macro-F1 | Mean calibrated Macro-F1 | Mean features |',
           '|---|---:|---:|---:|',
           f'| DMSFA | {df.dmsfa_original.mean():.5f} | **{mean_d:.5f}** | {df.dmsfa_mean_features.mean():.2f} |',
           f'| Full-feature FedAvg | {df.fedavg_original.mean():.5f} | **{mean_f:.5f}** | 39.00 |','',
           f'- Mean paired Macro-F1 difference, DMSFA minus calibrated FedAvg: **{differences.mean():+.5f}**; exploratory paired 95% t-CI {ci}.',
           f'- Relative improvement of means vs calibrated FedAvg: **{100*(mean_d/mean_f-1):+.2f}%**.',
           f'- Target of at least 5% over strongest original or calibrated FedAvg means: **{pass5}**.',
           f'- Seeds passing their own 5%-over-strongest control targets: **{int(df.met_5pct_this_seed.sum())}/{n}**.',
           '- Do not claim this demonstrates original Fed-FeRe superiority, Eq18 hard-quality feasibility, or 5% wins in every experiment.', '']
    (output/'E7_CALIBRATION_5SEED_REPORT.md').write_text('\n'.join(lines))
    print('AGGREGATE:',output/'E7_CALIBRATION_5SEED_REPORT.md')
    print('Mean DMSFA:',round(mean_d,5),'Mean calibrated FedAvg:',round(mean_f,5),'5% achieved:',pass5)
    return output

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--data-dir',default=str(PROJECT/'data/processed'))
    p.add_argument('--e7-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_07/Results/BinaryMulticlass_v4'))
    p.add_argument('--output-root',default=str(PROJECT/'DMSFA_Experiments/Experiment_07/Results/SavedModelCalibration_v1'))
    p.add_argument('--device',choices=['auto','cpu','mps'],default='auto')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--aggregate-seeds',type=int,nargs='+',default=None)
    args=p.parse_args(argv)
    if args.aggregate_seeds:return aggregate(args.output_root,args.aggregate_seeds)
    return run(args)

if __name__=='__main__':main()
