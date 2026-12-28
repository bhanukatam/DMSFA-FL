"""DMSFA-FL v4 experimental quality-first *revised* feature allocation.

Maximize a measured, locally retrained subset score with small feature-cost
penalty and explicit risk-dependent absolute quality shortfall penalty:

    U(S) = F1_select(S) - w_cost*C(S)/B
           - w_deficit*(1+risk)*max(0, Q_abs-F1_select(S))

Subject to hard C(S)<=B and K_min<=|S|<=K_max. This is NOT the original
minimum-cost Eq.(18). Candidate evaluation uses selection-only local data.
Independent certification is done by the main runner AFTER selection.

Bounded greedy additions/swaps + max-budget prefix candidate; the search is
heuristic, does NOT prove global optimality, and can still fail Q_abs.
"""
from __future__ import annotations
import time
import numpy as np
from dmsfa_core import make_mask


def quality_first_utility(q,cost,budget,target,risk,w_cost=.005,w_deficit=.75):
    vals=[q,cost,budget,target,risk,w_cost,w_deficit]
    if not np.isfinite(vals).all() or not (0<=q<=1 and 0<=target<=1 and 0<=risk<=1):
        raise ValueError('Invalid quality-first objective inputs')
    if budget<=0 or cost<0 or w_cost<0 or w_deficit<0:
        raise ValueError('Invalid cost/budget/weights')
    return float(q-w_cost*cost/budget-w_deficit*(1+risk)*max(0.,target-q))


def select_quality_first_retrained(client,context,trainer,*,q_full=None,
        relative_target=None,max_candidate_trainings=12,candidate_batch=3,
        starting_features=23,max_additions=16,max_swaps=2,
        w_cost=.005,w_deficit=.75):
    started=time.perf_counter()
    costs=np.asarray(context['costs'],dtype=float)
    rank=np.asarray(context['rank'],dtype=int)
    d=len(costs);budget=float(context['budget']);risk=float(context['risk'])
    target=float(context['target']);kmin=int(context['kmin']);kmax=int(context['kmax'])
    if not (d>0 and len(rank)==d and set(rank.tolist())==set(range(d)) and 1<=kmin<=kmax<=d):
        raise ValueError('Invalid feature ranking/cardinality bounds')
    if not np.isfinite(costs).all() or (costs<=0).any() or not np.isfinite(budget):
        raise ValueError('Invalid feature costs or budget')
    if (max_candidate_trainings<2 or candidate_batch<1 or max_additions<0 or max_swaps<0 or
        min(w_cost,w_deficit)<0 or not 0<=risk<=1 or not 0<=target<=1):
        raise ValueError('Invalid optimization parameters')
    rankpos={int(j):i for i,j in enumerate(rank)}
    cheapest=sorted(range(d),key=lambda j:(costs[j],rankpos[j],j))[:kmin]
    if float(costs[cheapest].sum())>budget+1e-9:
        return None,None,dict(status='resource_infeasible_skip_update',resource_feasible=False,
          quality_met=False,relative_quality_met=False,target=target,
          relative_target=relative_target,full_reference_quality=q_full,
          quality_deficit=None,selected_features=0,selected_cost=0.,budget=budget,
          risk=risk,resources=context['resources'],candidate_trainings=0,
          selector_candidate_trainings=0,training_seconds=0.,
          selector_seconds=time.perf_counter()-started,
          stop_reason='minimum_cardinality_over_budget',skip_update=True)
    def prefix(upto):
        selected=[];used=0.
        for j in rank:
            j=int(j)
            if len(selected)>=upto:break
            if used+costs[j]<=budget+1e-9:
                selected.append(j);used+=float(costs[j])
        if len(selected)<kmin:selected=cheapest
        return make_mask(d,selected)
    initial=prefix(max(kmin,min(int(starting_features),kmax)))
    maximal=prefix(kmax)
    cache={};training_seconds=0.;calls=0
    def assess(mask):
        nonlocal calls,training_seconds
        key=tuple(np.flatnonzero(mask).tolist())
        if key not in cache:
            if calls>=max_candidate_trainings:return None
            q,state,elapsed=trainer(mask)
            if not np.isfinite(q) or not 0<=float(q)<=1 or not np.isfinite(elapsed) or elapsed<0:
                raise ValueError('Invalid retrained candidate evaluation')
            c=float(costs[mask].sum())
            if c>budget+1e-8 or not kmin<=int(mask.sum())<=kmax:
                raise AssertionError('Evaluated infeasible subset')
            u=quality_first_utility(float(q),c,budget,target,risk,w_cost,w_deficit)
            cache[key]=(u,float(q),state,float(elapsed),c)
            calls+=1;training_seconds+=float(elapsed)
        return cache[key]
    def is_better(m1,e1,m2,e2):
        if e2 is None:return True
        # Hard quality-first score followed by cheaper subset, stable tie-breaking.
        return (e1[0]>e2[0]+1e-10 or
            (abs(e1[0]-e2[0])<=1e-10 and
             (e1[4]<e2[4]-1e-10 or
              (abs(e1[4]-e2[4])<=1e-10 and tuple(np.flatnonzero(m1))<tuple(np.flatnonzero(m2))))))
    e0=assess(initial)
    current_mask=initial.copy();current_e=e0
    best_mask=initial.copy();best_e=e0
    em=assess(maximal)
    if is_better(maximal,em,best_mask,best_e):
        best_mask=maximal.copy();best_e=em
    # Start from the better of initial and max budget prefix. This avoids
    # stopping merely because a large and helpful subset is not reachable by
    # short one-step improvements.
    current_mask=best_mask.copy();current_e=best_e
    additions=0;swaps=0;stop='search_budget_exhausted'
    while calls<max_candidate_trainings and additions+swaps<max_additions+max_swaps:
        remaining=[int(j) for j in rank if not current_mask[j]]
        candidates=[]
        if additions<max_additions and current_mask.sum()<kmax:
            for j in remaining:
                if current_e[4]+costs[j]<=budget+1e-9:
                    trial=current_mask.copy();trial[j]=True
                    candidates.append(('addition',trial))
        # Allow substitutions even at cardinality / resource capacity.
        if swaps<max_swaps:
            for j in remaining[:max(candidate_batch,2)]:
                for remove in [int(x) for x in rank[::-1] if current_mask[x]][:max(candidate_batch,2)]:
                    trial=current_mask.copy();trial[remove]=False;trial[j]=True
                    if float(costs[trial].sum())<=budget+1e-9:
                        candidates.append(('swap',trial))
        if not candidates:
            stop='no_feasible_neighbor';break
        trial_best=None;no_more=False
        # Explicitly evaluate as many of the finite available candidates as
        # budget permits, not just frozen-model marginal screening.
        for move,trial in candidates:
            trial_e=assess(trial)
            if trial_e is None:
                no_more=True;break
            if is_better(trial,trial_e,best_mask,best_e):
                best_mask=trial.copy();best_e=trial_e
            if trial_e[0]>current_e[0]+1e-10 and (trial_best is None or
                        is_better(trial,trial_e,trial_best[1],trial_best[2])):
                trial_best=(move,trial.copy(),trial_e)
        if trial_best is None:
            stop='search_budget_exhausted' if no_more else 'no_positive_retrained_utility_gain'
            break
        move,current_mask,current_e=trial_best
        if move=='addition':additions+=1
        else:swaps+=1
        if calls>=max_candidate_trainings:
            stop='search_budget_exhausted';break
        stop='improved_by_'+move
    m=best_mask;u,q,st,_,c=best_e
    abs_met=bool(q>=target)
    rel_met=(bool(q>=relative_target) if relative_target is not None else None)
    return m,st,dict(status=('quality_sufficient_resource_feasible_heuristic' if abs_met
           else 'quality_deficient_resource_feasible_quality_first'),
           resource_feasible=True,quality_met=abs_met,relative_quality_met=rel_met,
           target=target,relative_target=relative_target,full_reference_quality=q_full,
           achieved_quality=q,quality_deficit=max(0.,target-q),
           relative_deficit=max(0.,relative_target-q) if relative_target is not None else None,
           soft_objective=-u,quality_first_utility=u,
           quality_first_w_cost=float(w_cost),quality_first_w_deficit=float(w_deficit),
           selected_features=int(m.sum()),selected_cost=c,budget=budget,risk=risk,
           resources=context['resources'],candidate_trainings=calls+int(q_full is not None),
           selector_candidate_trainings=calls,training_seconds=training_seconds,
           selector_seconds=time.perf_counter()-started,stop_reason=stop,
           greedy_additions=additions,swaps=swaps,skip_update=False)
