"""Synthetic tests of revised math, hard resource constraints, and split certification."""
from __future__ import annotations
import numpy as np
from soft_formulation import relative_target,soft_objective,select_soft_retrained
from run_dmsfa_fl import prepare_disjoint_validation


def self_test_v3():
    assert relative_target(.5,1.,.01,.04)[0]==.49
    assert abs(relative_target(.5,0.,.01,.04)[0]-.46)<1e-12
    assert abs(soft_objective(.4,20.,30.,.6,.45,.5,.01,1.,1.)-
               (.01*20/30+1.5*.2+.05))<1e-12
    # Candidate 2 is useful even though the initial mask meets a relaxed
    # retention threshold, because absolute quality gap is penalized.
    values={frozenset({0,1}):.32,frozenset({0,1,2}):.47,frozenset({0,1,3}):.31,
            frozenset({0,1,2,3}):.46}
    def oracle(mask):
        return values.get(frozenset(np.flatnonzero(mask)),.1), {'mock':True},.001
    ctx={'costs':np.ones(4), 'rank':np.arange(4),'budget':3.,'kmin':2,'kmax':4,
         'target':.6,'risk':.5,
         'resources':{'cpu':.8,'memory':.8,'energy':.8,'bandwidth':.8}}
    mask,st,p=select_soft_retrained(None,ctx,oracle,q_full=.48,
                max_candidate_trainings=6,candidate_batch=2,starting_features=2,max_swaps=0)
    assert set(np.flatnonzero(mask))=={0,1,2},(mask,p)
    assert p['resource_feasible'] and not p['quality_met'] and p['relative_quality_met']
    assert abs(p['quality_deficit']-.13)<1e-9
    assert p['selected_cost']<=ctx['budget']
    ctx['budget']=1.
    mask,st,p=select_soft_retrained(None,ctx,oracle,q_full=.48,
                max_candidate_trainings=3,starting_features=2)
    assert mask is None and p['status']=='resource_infeasible_skip_update'
    # Split client-local validation without overlap or selector access to cert.
    x=np.arange(100,dtype=np.float32).reshape(50,2)
    clients=[{'X_val':x.copy(),'y_val':np.repeat(np.arange(5),10)}]
    prepare_disjoint_validation(clients,42,.5)
    assert len(clients[0]['y_select'])+len(clients[0]['y_cert'])==50
    assert set(clients[0]['X_select'][:,0]).isdisjoint(set(clients[0]['X_cert'][:,0]))
    assert clients[0]['X_val'] is None
    print('PASS: revised slack objective, risk-adaptive retention, resource hard cap, independent certification')
    print('NO REAL PROJECT DATA OR HELD-OUT TEST DATA ACCESSED')

if __name__=='__main__':self_test_v3()
