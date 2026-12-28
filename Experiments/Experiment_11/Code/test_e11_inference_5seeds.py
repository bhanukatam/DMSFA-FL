#!/usr/bin/env python3
"""Synthetic-only smoke tests. Does not inspect real project TRAIN or TEST."""
import csv
import importlib.util
import json
import tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('e11aggregate',HERE/'aggregate_e11_inference_5seeds.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def test():
  with tempfile.TemporaryDirectory(prefix='e11_fiveseed_synthetic_') as td:
    root=Path(td)
    for seed in m.SEEDS:
      name=m.E2_STEM.format(seed=seed)
      d=root/'DMSFA_Experiments/Experiment_11/Results/CurrentInference_Validation'/name
      d.mkdir(parents=True)
      (d/'e11_inference_manifest.json').write_text(json.dumps(dict(seed=seed,source_run=f'/fake/{name}',final_round=5,device='mps',batch_size=256,repeats=100)))
      data=[]
      for i,method in enumerate(m.EXPECTED_METHODS):
        value=0.001+0.00002*i+seed/1e8
        data.append(dict(method=method,device='mps',client_mean_median_ms_per_sample=value,
               client_worst_median_ms_per_sample=value+0.00003,union_median_ms_per_sample=value+0.00001,
               mean_client_features=27,union_features=36,model_parameters=5762,
               checkpoint_tensors_bytes=23048,batch_size=256,iterations=100))
      with (d/'e11_inference_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    output=root/'report'
    stats=m.aggregate(root,output,figures=False)
    assert len(stats)==4 and (output/'E11_INFERENCE_FIVESEED_REPORT.md').exists()
    d=root/'DMSFA_Experiments/Experiment_11/Results/CurrentInference_Validation'/m.E2_STEM.format(seed=2026)
    (d/'e11_inference_summary.csv').unlink()
    try:m.aggregate(root,output,figures=False)
    except ValueError as e:assert 'Incomplete' in str(e)
    else:raise AssertionError('Missing seed not rejected')
    with (d/'e11_inference_summary.csv').open('w',newline='') as f:
      w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    manifest_file=d/'e11_inference_manifest.json'
    x=json.loads(manifest_file.read_text());x['batch_size']=128;manifest_file.write_text(json.dumps(x))
    try:m.aggregate(root,output,figures=False)
    except ValueError as e:assert 'mismatch' in str(e)
    else:raise AssertionError('Timing protocol mismatch not rejected')
  print('PASS synthetic E11: five-seed matching, summary, paired analysis, strict missing-seed and protocol rejection')
  print('PASS E11 tests: no actual project dataset or held-out TEST accessed')
if __name__=='__main__':test()
