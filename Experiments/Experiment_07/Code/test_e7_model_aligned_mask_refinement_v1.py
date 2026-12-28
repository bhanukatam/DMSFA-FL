#!/usr/bin/env python3
"""Synthetic structural checks — no project data, no trained-model data read."""
import numpy as np
from e7_model_aligned_mask_refinement_v1 import stable_mask_search

def run():
    mask=np.array([1,1,0,0,0],dtype=bool)
    costs=np.array([1.,1.,1.,1.,1.])
    importance=np.array([1.,.1,4.,2.,.3])
    def quality(m):return .30+(.25 if m[2] else 0.)+(.01 if m[0] else 0.)
    candidate,rec=stable_mask_search(mask,costs,2.,importance,quality,swaps=1,
                                     remove_pool=2,add_pool=3,min_gain=.001)
    assert np.array_equal(candidate,np.array([1,0,1,0,0],dtype=bool)),candidate
    assert rec['refined_selection_f1']>rec['original_selection_f1']
    assert rec['cost']==2 and candidate.sum()==mask.sum()
    again,rec2=stable_mask_search(mask,costs,2.,importance,quality,swaps=1,
                                  remove_pool=2,add_pool=3,min_gain=.001)
    assert np.array_equal(again,candidate) and rec2==rec
    none,zero=stable_mask_search(mask,costs,2.,importance,lambda m:.5,
                                 swaps=2,remove_pool=2,add_pool=3,min_gain=.001)
    assert np.array_equal(none,mask) and zero['swaps_accepted']==0
    uneven=np.array([1.,1.,2.,1.,1.])
    no_cost,_=stable_mask_search(mask,uneven,2.,importance,quality,
                                 swaps=1,remove_pool=2,add_pool=3,min_gain=.001)
    assert not no_cost[2] and no_cost.sum()==2  # improvement not allowed to exceed budget
    try:stable_mask_search(mask,costs,1.,importance,quality)
    except ValueError:pass
    else:raise AssertionError('failed to reject over-budget source mask')
    try:stable_mask_search(mask,costs,2.,importance,lambda m:1.1)
    except ValueError:pass
    else:raise AssertionError('failed to reject invalid score')
    print('PASS post-aggregation mask repair synthetic: strictly positive gain, 1:1 swap, cost constraint, deterministic ties, no improvement fallback, invalid input guards.')
    print('NO project dataset, TEST, checkpoints, or saved E7 results accessed.')

if __name__=='__main__':run()
