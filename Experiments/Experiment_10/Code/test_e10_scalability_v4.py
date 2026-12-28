#!/usr/bin/env python3
"""Synthetic E10 aggregation checks; never reads original project data."""
from __future__ import annotations
import json,tempfile
from pathlib import Path
from aggregate_e10_scalability_v4 import aggregate,arm_path


def write_arm(root,seed,n,f1,js,signature='same-pool',init='init-hash'):
    p=arm_path(root,seed,n,2,2,6,.3)
    p.mkdir(parents=True,exist_ok=True)
    config=dict(seed=seed,clients=n,rounds=2,epochs=2,candidate_trainings=6,
                alpha=.3,regime='noniid',loss='balanced',torch_threads=2)
    manifest={'config':config,'regime':'noniid','data_sources':['splits/train.csv','splits/validation.csv'],
        'no_test_access':True,'source_sha256':{'a':'fixed-source'}}
    summary={'complete':True,'active_clients':n,'pool_signature':{'train_source_sha256':signature},
        'model_init_sha256':init,'mean_global_validation_client_mask_f1':f1,
        'global_union_macro_f1':f1+.01,'mean_independent_local_certification_macro_f1':f1-.02,
        'mean_client_features':27.5,'mean_train_js_divergence_bits':js,'mean_train_classes':28.0,
        'elapsed_wall_seconds':float(n*2),'all_round_resource_violations':0,
        'all_round_quality_successes':0}
    (p/'manifest.json').write_text(json.dumps(manifest));(p/'summary.json').write_text(json.dumps(summary))
    (p/'RUN_COMPLETE.txt').write_text('done')
    return p


def run_tests():
    with tempfile.TemporaryDirectory(prefix='e10_synthetic_') as td:
        root=Path(td)/'e10';fallback=Path(td)/'e8';out=Path(td)/'report'
        (Path(td)/'test.csv').write_text('TEST MUST NOT BE OPENED\nmalformed,malformed')
        write_arm(root,42,5,.38,.29)
        write_arm(root,42,20,.32,.41)
        e8=write_arm(fallback,42,10,.37,.30)
        meta=aggregate(root,fallback,out,[42],[5,10,20])
        assert meta['complete_seed_groups']==[42]
        assert len(meta['reused_e8_10client_arms'])==1
        assert (out/'E10_SCALABILITY_REPORT.md').exists()
        assert (out/'E10_macro_f1_vs_clients.png').stat().st_size>1000
        assert (out/'E10_features_vs_clients.png').stat().st_size>1000
        report=(out/'E10_SCALABILITY_REPORT.md').read_text()
        assert '0.37000' in report and '0.32000' in report
        # Partial seeds must be shown as incomplete, not silently complete.
        partial=aggregate(root,fallback,Path(td)/'partial',[42,123],[5,10,20])
        assert len(partial['complete_seed_groups'])==1 and len(partial['missing_arms'])==3
        # Configuration or initial-state mismatch must be a hard error.
        wrong=json.loads((e8/'summary.json').read_text())
        wrong['model_init_sha256']='wrong-init'
        (e8/'summary.json').write_text(json.dumps(wrong))
        try:aggregate(root,fallback,Path(td)/'invalid',[42],[5,10,20])
        except ValueError as e:assert 'initial global models differ' in str(e)
        else:raise AssertionError('Mismatched initialization accepted!')
        wrong['model_init_sha256']='init-hash'
        (e8/'summary.json').write_text(json.dumps(wrong))
        # Incomplete (already-created) arm cannot be hidden by fallback.
        blocked=arm_path(root,42,10,2,2,6,.3)
        blocked.mkdir(parents=True)
        (blocked/'RUN_INCOMPLETE.txt').write_text('interrupted')
        try:aggregate(root,fallback,Path(td)/'invalid2',[42],[5,10,20])
        except ValueError as e:assert 'Incomplete' in str(e)
        else:raise AssertionError('Incomplete arm ignored')
        assert (Path(td)/'test.csv').read_text().startswith('TEST MUST NOT BE OPENED')
    print('PASS E10 synthetic: 5/10/20, E8 seed42 10-client reuse, figures, reports, missing-seed safety')
    print('PASS E10 synthetic: pool/initialization integrity, incomplete-run protection, TEST untouched')

if __name__=='__main__':run_tests()
