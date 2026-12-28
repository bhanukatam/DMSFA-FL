"""Data-free Eq18 selector verification including exact oracle comparisons."""
import itertools, json, sys, math
from pathlib import Path
import numpy as np
from eq18_constrained_selector_v1 import select_eq18_bounded_retrained, certify_once


def make_trainer(qfun):
    calls=[]
    def trainer(mask):
        tup=tuple(np.flatnonzero(mask))
        calls.append(tup)
        return qfun(set(tup)),{'features':tup},0.
    return trainer,calls


def context(costs,budget,target,kmin,kmax,rank=None):
    d=len(costs)
    return {'costs':np.asarray(costs,dtype=float),'rank':np.arange(d) if rank is None else rank,
            'budget':budget,'target':target,'kmin':kmin,'kmax':kmax,'risk':.5,'resources':{}}


def check_exact():
    costs=[1,2,2,5]
    def f(x):return min(1., .1+.36*(0 in x)+.4*(1 in x)+.3*(2 in x)+.81*(3 in x))
    ctx=context(costs,6,.8,1,3)
    tr,calls=make_trainer(f)
    mask,st,p=select_eq18_bounded_retrained(None,ctx,tr,max_candidate_trainings=30)
    true_feasible=[]
    for k in range(1,4):
        for trial in itertools.combinations(range(4),k):
            if sum(costs[j] for j in trial)<=6 and f(set(trial))>=.8:
                true_feasible.append((sum(costs[j] for j in trial),-f(set(trial)),trial))
    assert true_feasible
    expect=min(true_feasible)[2]
    assert tuple(np.flatnonzero(mask))==expect,(expect,st)
    assert p['globally_optimal'] and p['searched_all_cardinality_subsets']
    assert p['quality_met'] and not p['skip_update']
    assert len(calls)==p['candidate_trainings']
    assert all(sum(costs[j] for j in trial)<=6 for trial in calls)
    return {'exact_optimal_set':list(expect),'exact_optimal_cost':p['selected_cost'],
            'trainings':p['candidate_trainings']}


def check_quality_unmet():
    ctx=context([1,1,1],3,.95,1,3)
    tr,calls=make_trainer(lambda x:.2)
    mask,st,p=select_eq18_bounded_retrained(None,ctx,tr,max_candidate_trainings=7)
    assert mask is st is None
    assert p['infeasible_proven_for_fixed_evaluation']
    assert p['status']=='quality_infeasible_in_exhaustive_tested_space'
    assert p['globally_optimal']==False
    assert len(calls)==7


def check_budget_infeasible():
    tr,calls=make_trainer(lambda x:1.)
    mask,st,p=select_eq18_bounded_retrained(None,context([2,3,4],4,.5,2,3),tr)
    assert mask is st is None and p['status']=='resource_infeasible_proven_by_kmin'
    assert p['candidate_trainings']==0 and not calls


def check_bounded_not_proof():
    ctx=context([1.]*39,22,.7,6,39)
    tr,calls=make_trainer(lambda x:.35+.005*len(x))
    mask,st,p=select_eq18_bounded_retrained(None,ctx,tr,max_candidate_trainings=12)
    assert mask is st is None
    assert len(calls)<=12
    assert p['status']=='quality_unmet_bounded_search' and not p['infeasible_proven_for_fixed_evaluation']
    assert all(6<=len(x)<=39 and len(x)<=22 for x in calls)
    return {'bounded_status':p['status'],'trainings':len(calls),
            'best_quality':p['best_diagnostic_quality']}


def check_risk_threshold():
    def qfunc(selected):return len(selected)/3.
    low=context([1,1,1],3,.6,1,3)
    high=context([1,1,1],3,.9,1,3)
    a,_,pa=select_eq18_bounded_retrained(None,low,make_trainer(qfunc)[0],max_candidate_trainings=7)
    b,_,pb=select_eq18_bounded_retrained(None,high,make_trainer(qfunc)[0],max_candidate_trainings=7)
    assert a is not None and b is not None
    assert pa['selected_features']==2 and pb['selected_features']==3


def check_certification():
    tr,_=make_trainer(lambda x:1.)
    m,s,p=select_eq18_bounded_retrained(None,context([1,1],2,.8,1,2),tr,max_candidate_trainings=3)
    assert m is not None
    badm,bads,badp=certify_once(m,s,p,lambda m,s:.2)
    assert badm is bads is None and badp['certification_status']=='certification_failed_skip_update'
    goodm,goods,goodp=certify_once(m,s,p,lambda m,s:.9)
    assert goodm is not None and goods is not None and goodp['certification_status']=='certification_passed'


def main():
    results={'exact':check_exact()}
    check_quality_unmet();check_budget_infeasible()
    results['bounded']=check_bounded_not_proof()
    check_certification();check_risk_threshold()
    results['checks_passed']=['exhaustive_oracle','selection_quality_gate','resource_infeasibility_proof',
        'bounded_search_no_false_infeasibility','candidate_cap','one_time_certification_gate','controlled_risk_target_response','no_dataset_access']
    print('PASS Eq18 constrained selector: all 8 synthetic safeguards',file=sys.stderr)
    return results

if __name__=='__main__':print(json.dumps(main(),indent=2))
