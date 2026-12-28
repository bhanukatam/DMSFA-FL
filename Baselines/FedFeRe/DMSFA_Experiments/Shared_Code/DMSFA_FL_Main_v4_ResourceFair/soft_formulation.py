"""Exploratory RISK-ADAPTIVE FEASIBILITY-AWARE DMSFA revision.

This is NOT Eq.18: it is an explicitly revised soft-constrained problem.

For S in hard-resource-feasible family M_i(t), minimize
 J(S) = lambda_c C(S)/B_i
      + lambda_a (1 + rho_i) max(0, Q_abs_i - Q_i(S))
      + lambda_r max(0, Q_rel_i - Q_i(S)),
 where Q_abs_i=Q_min+rho_i(Q_max-Q_min), and
 Q_rel_i=max(0,Q_full_i - [eps_high-(eps_high-eps_low)*rho_i]).
Q_full_i is obtained by training a full-feature reference from the SAME
current round state and measuring on the LOCAL SELECTION validation data.
The full reference is informational; it need not satisfy resource constraints.

Every selected candidate is independently retrained from the same initial
round state. Finite greedy search is not an optimum or Eq18 feasibility proof.
The final selection is independently *certified* by the runner on a disjoint
local validation partition; report absolute quality failures even if the
relative reference target is satisfied.
"""
from __future__ import annotations
import time
import numpy as np
from dmsfa_core import make_mask


def relative_target(q_full:float,risk:float,eps_low:float,eps_high:float):
    if not 0<=risk<=1 or not 0<=eps_low<=eps_high<=1 or not 0<=q_full<=1:
        raise ValueError('Invalid reference, risk, or retention tolerance')
    tolerance=eps_high-(eps_high-eps_low)*risk
    return max(0.,float(q_full)-tolerance),tolerance


def soft_objective(q:float,cost:float,budget:float,target_abs:float,target_rel:float,
                   risk:float,w_cost:float,w_abs:float,w_rel:float):
    if not all(np.isfinite([q,cost,budget,target_abs,target_rel,risk,w_cost,w_abs,w_rel])):
        raise ValueError('Nonfinite revised objective')
    if not (0<=q<=1 and 0<=target_abs<=1 and 0<=target_rel<=1 and 0<=risk<=1):
        raise ValueError('Invalid quality or risk')
    if budget<=0 or cost<0 or min(w_cost,w_abs,w_rel)<0:
        raise ValueError('Invalid budget, cost, or penalties')
    da=max(0.,target_abs-q)
    dr=max(0.,target_rel-q)
    return float(w_cost*cost/budget + w_abs*(1+risk)*da + w_rel*dr)


def select_soft_retrained(client,context,trainer,*,q_full,max_candidate_trainings=16,
                          candidate_batch=4,max_additions=16,starting_features=20,
                          eps_low=.01,eps_high=.04,w_cost=.01,w_abs=1.,w_rel=1.,
                          max_swaps=2):
    """Budgeted retrained-subset coordinate search; returns mask, state, policy.

    TRAINER(mask) must train from identical round weights/seed, and evaluate
    candidate score on *selection* validation only. No test/global-report use.

    Absolute and relative target satisfaction must be separately certified by
    the runner; returned quality figures are SEARCH scores, not certificates.
    """
    start=time.perf_counter()
    costs=np.asarray(context['costs'],dtype=float)
    rank=np.asarray(context['rank'],dtype=int)
    d=len(costs);budget=float(context['budget']);risk=float(context['risk'])
    ka=int(context['kmin']);kb=int(context['kmax']);target_abs=float(context['target'])
    if not (len(rank)==d and set(rank.tolist())==set(range(d)) and 1<=ka<=kb<=d):
        raise ValueError('Invalid rank or cardinality')
    if not (np.isfinite(costs).all() and (costs>0).all() and np.isfinite(budget)):
        raise ValueError('Invalid costs/budget')
    if max_candidate_trainings<1 or candidate_batch<1 or max_additions<0 or max_swaps<0:
        raise ValueError('Invalid search budget')
    q_rel,tolerance=relative_target(float(q_full),risk,eps_low,eps_high)
    ranks={int(j):i for i,j in enumerate(rank)}
    cheapest=sorted(range(d),key=lambda j:(costs[j],ranks[j],j))[:ka]
    if costs[cheapest].sum()>budget+1e-9:
        return None,None,dict(status='resource_infeasible_skip_update',resource_feasible=False,
           quality_met=False,relative_quality_met=False,selection_status='resource_infeasible',
           target=target_abs,relative_target=q_rel,full_reference_quality=float(q_full),
           relative_tolerance=tolerance,candidate_trainings=0,selected_features=0,
           selected_cost=0.,budget=budget,risk=risk,resources=context['resources'],
           skip_update=True,stop_reason='minimum_cardinality_over_budget',
           training_seconds=0.,selector_seconds=time.perf_counter()-start)
    selected=[];running_cost=0.
    for j in rank:
        j=int(j)
        if len(selected)>=max(ka,min(starting_features,kb)):break
        if running_cost+costs[j]<=budget+1e-9:
            selected.append(j);running_cost+=costs[j]
    if len(selected)<ka:
        selected=cheapest;running_cost=float(costs[selected].sum())
    mask=make_mask(d,selected)
    cache={};training_seconds=0.;candidate_calls=0
    def assessed(m):
        nonlocal training_seconds,candidate_calls
        key=tuple(np.flatnonzero(m))
        if key not in cache:
            if candidate_calls>=max_candidate_trainings:return None
            q,st,seconds=trainer(m)
            if not np.isfinite(q) or not 0<=float(q)<=1:raise ValueError('Non-finite subset quality')
            cache[key]=(float(q),st,float(seconds))
            candidate_calls+=1;training_seconds+=float(seconds)
        return cache[key]
    def value(q,m):
        c=float(costs[m].sum())
        return soft_objective(q,c,budget,target_abs,q_rel,risk,w_cost,w_abs,w_rel)
    first=assessed(mask)
    q,st,_=first
    current=(mask.copy(),q,st,value(q,mask))
    best=current
    additions=0;swaps=0;stop_reason='search_budget_exhausted'
    # First, examine affordable additions. Rather than stop at the first
    # negative-gain shortlist, scan successive MI-ranked blocks (bounded).
    while candidate_calls<max_candidate_trainings and additions<max_additions:
        m,q,st,objective=current
        if m.sum()>=kb:
            stop_reason='cardinality_cap';break
        remaining=[int(j) for j in rank if not m[j] and float(costs[m].sum())+costs[j]<=budget+1e-9]
        if not remaining:
            stop_reason='resource_cap';break
        proposal=None
        for offset in range(0,len(remaining),candidate_batch):
            for j in remaining[offset:offset+candidate_batch]:
                candidate=m.copy();candidate[j]=True
                got=assessed(candidate)
                if got is None:break
                cq,cst,_=got;new_obj=value(cq,candidate)
                # Evaluate score improvement / incremental resource cost.
                reduction=objective-new_obj
                key=(reduction/float(costs[j]),reduction,-float(costs[j]),-j)
                if reduction>1e-10 and (proposal is None or key>proposal[0]):
                    proposal=(key,candidate,cq,cst,new_obj)
            if candidate_calls>=max_candidate_trainings:break
        if proposal is None:
            stop_reason='no_objective_improvement' if candidate_calls<max_candidate_trainings else 'search_budget_exhausted'
            break
        _,m,q,st,objective=proposal
        current=(m,q,st,objective);additions+=1
        if objective<best[3]-1e-10 or abs(objective-best[3])<=1e-10 and costs[m].sum()<costs[best[0]].sum():
            best=current
    # Bounded one-for-one exchanges; avoids irreversible MI-prefix choices.
    # Only used when evaluations remain, and always respects hard budgets.
    while candidate_calls<max_candidate_trainings and swaps<max_swaps:
        m,q,st,objective=current
        candidate=None
        # Restrict candidates to highest-ranked absent / lowest-ranked present.
        absent=[int(j) for j in rank if not m[j]][:candidate_batch]
        present=[int(j) for j in rank[::-1] if m[j]][:candidate_batch]
        for add in absent:
            for remove in present:
                trial=m.copy();trial[remove]=False;trial[add]=True
                if float(costs[trial].sum())>budget+1e-9:continue
                got=assessed(trial)
                if got is None:break
                tq,tst,_=got;to=value(tq,trial)
                if to<objective-1e-10 and (candidate is None or to<candidate[0]):
                    candidate=(to,trial,tq,tst)
            if candidate_calls>=max_candidate_trainings:break
        if candidate is None:break
        objective,m,q,st=candidate
        current=(m,q,st,objective);swaps+=1
        if objective<best[3]-1e-10:best=current
        stop_reason='improved_by_swap'
    # One independently retrained maximum feasible MI-ranked mask can rescue
    # a greedy local optimum. Compare OBJECTIVE, not an arbitrary score.
    if candidate_calls<max_candidate_trainings:
        fb=[];fc=0.
        for j in rank:
            if len(fb)>=kb:break
            if fc+costs[int(j)]<=budget+1e-9:
                fb.append(int(j));fc+=costs[int(j)]
        fallback=make_mask(d,fb)
        got=assessed(fallback)
        if got is not None:
            fq,fst,_=got;fo=value(fq,fallback)
            if fo<best[3]-1e-10:best=(fallback.copy(),fq,fst,fo);stop_reason+=';best_feasible_MI_fallback'
    mask,q,trained,obj=best
    cost=float(costs[mask].sum())
    met=bool(q>=target_abs)
    relative_met=bool(q>=q_rel)
    if not ka<=int(mask.sum())<=kb or cost>budget+1e-8:
        raise AssertionError('Revised mask violates resource/cardinality hard constraints')
    return mask,trained,dict(
        status=('quality_sufficient_resource_feasible_heuristic' if met else
                'quality_deficient_resource_feasible_soft_penalty'),
        resource_feasible=True,quality_met=met,relative_quality_met=relative_met,
        target=target_abs,relative_target=q_rel,full_reference_quality=float(q_full),
        relative_tolerance=tolerance,achieved_quality=float(q),
        quality_deficit=float(max(0.,target_abs-q)),
        relative_deficit=float(max(0.,q_rel-q)),
        soft_objective=float(obj),soft_weight_cost=float(w_cost),
        soft_weight_absolute=float(w_abs),soft_weight_retention=float(w_rel),
        candidate_trainings=int(candidate_calls+1), # +1 FULL reference training outside this selector
        selector_candidate_trainings=int(candidate_calls),
        training_seconds=float(training_seconds),
        selector_seconds=float(time.perf_counter()-start),
        stop_reason=stop_reason,greedy_additions=additions,swaps=swaps,
        selected_features=int(mask.sum()),selected_cost=cost,budget=budget,
        risk=risk,resources=context['resources'],skip_update=False)
