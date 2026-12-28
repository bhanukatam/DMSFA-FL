"""Independent research prototype: bounded, feasible-first approximation to Eq.18.

DOES NOT replace v4/E12 or imply global optimality. Models feature costs as
positive scalar proxies and assumes the caller supplies a TRAIN-only candidate
trainer and disjoint local SELECTION evaluator in the trainer callback.

Caller contract: trainer(mask: np.ndarray[bool]) -> (macro_f1, model_state, seconds)
Each trial must start from the SAME frozen global model, seed and local TRAIN.
Never touch a held-out TEST split. Candidate F1 is selection-only; certify a
single final candidate on a DISJOINT certification split before accepting it.
"""
from __future__ import annotations
from itertools import combinations
from math import comb
import time
import numpy as np

TOL=1e-9


def _validate(context, max_candidate_trainings, candidate_batch, starting_features):
    costs=np.asarray(context['costs'],dtype=float)
    rank=np.asarray(context['rank'],dtype=int)
    d=len(costs);budget=float(context['budget']);target=float(context['target'])
    kmin=int(context['kmin']);kmax=int(context['kmax'])
    if d==0 or not np.isfinite(costs).all() or np.any(costs<=0):
        raise ValueError('Positive, finite feature costs are required')
    if len(rank)!=d or set(rank.tolist()) != set(range(d)):
        raise ValueError('rank must be a permutation of feature indices')
    if not (1<=kmin<=kmax<=d and np.isfinite(budget) and budget>=0):
        raise ValueError('Invalid bounds or budget')
    if not (np.isfinite(target) and 0<=target<=1):
        raise ValueError('Invalid absolute quality target')
    if max_candidate_trainings<1 or candidate_batch<1 or starting_features<1:
        raise ValueError('Invalid candidate/search limits')
    return costs,rank,d,budget,target,kmin,kmax


def select_eq18_bounded_retrained(client,context,trainer,*,q_full=None,
        max_candidate_trainings=12,candidate_batch=4,starting_features=23,
        max_additions=16,max_swaps=2,exact_if_small=True):
    """Return (mask, state, policy) only for selection-quality-sufficient masks.

    Exhaustive if all subsets within cardinality bounds fit the training cap
    and d<=12; otherwise bounded greedy using retrained Eq34 gain/cost.
    A bounded failure DOES NOT prove the global constrained problem infeasible.
    """
    began=time.perf_counter()
    costs,rank,d,budget,target,kmin,kmax=_validate(
        context,max_candidate_trainings,candidate_batch,starting_features)
    rankpos={int(j):i for i,j in enumerate(rank)}
    cheapest=sorted(range(d),key=lambda j:(costs[j],rankpos[j],j))[:kmin]
    min_cost=float(sum(costs[j] for j in cheapest))
    common={'target':target,'budget':budget,'risk':context.get('risk'),
            'resources':context.get('resources'), 'q_full':q_full,
            'max_candidate_trainings':int(max_candidate_trainings),
            'kmin':kmin,'kmax':kmax}
    if min_cost>budget+TOL:
        return None,None,{**common,'status':'resource_infeasible_proven_by_kmin',
            'resource_feasible':False,'quality_met':False,'skip_update':True,
            'proof_scope':'positive additive costs, given kmin and scalar budget',
            'globally_optimal':False,'candidate_trainings':0,'training_seconds':0.,
            'selector_seconds':time.perf_counter()-began,
            'stop_reason':'cheapest_kmin_exceeds_budget'}

    cache={};train_sec=0.;best_good=None;best_any=None
    def evaluate(selected):
        nonlocal train_sec,best_good,best_any
        key=tuple(sorted(set(map(int,selected))))
        if key in cache: return cache[key]
        if not(kmin<=len(key)<=kmax) or sum(costs[j] for j in key)>budget+TOL:
            return None
        if len(cache)>=max_candidate_trainings:return None
        mask=np.zeros(d,dtype=bool);mask[list(key)]=True
        q,state,seconds=trainer(mask)
        q=float(q);seconds=float(seconds)
        if not np.isfinite(q) or not 0<=q<=1 or not np.isfinite(seconds) or seconds<0:
            raise ValueError('Trainer returned invalid quality or duration')
        c=float(sum(costs[j] for j in key))
        row=(key,q,c,state)
        cache[key]=row;train_sec+=seconds
        if best_any is None or (-q,c,key)<(-best_any[1],best_any[2],best_any[0]):
            best_any=row
        if q+TOL>=target:
            # Eq18 objective: minimize cost subject to HARD quality, then maximize
            # quality only to break cost ties, then stable lexicographic mask.
            if best_good is None or (c,-q,key)<(best_good[2],-best_good[1],best_good[0]):
                best_good=row
        return row

    # Exhaustively enumerate only when the number of required retrainings fits
    # the prescribed cap. Counting all masks is conservative if budgets prune.
    candidate_count=sum(comb(d,k) for k in range(kmin,kmax+1)) if d<=12 else max_candidate_trainings+1
    exhaustive=bool(exact_if_small and d<=12 and candidate_count<=max_candidate_trainings)
    stop='exhaustive_enumeration' if exhaustive else 'bounded_greedy'
    if exhaustive:
        for k in range(kmin,kmax+1):
            for key in combinations(range(d),k):
                evaluate(key)
    else:
        def rank_prefix(size):
            chosen=[];total=0.
            for j in rank:
                j=int(j)
                if len(chosen)>=size:break
                if total+costs[j]<=budget+TOL:
                    chosen.append(j);total+=float(costs[j])
            return chosen if len(chosen)>=kmin else cheapest
        # Start with inexpensive cardinality floor, MI-informed target prefix,
        # and maximum rank prefix. Only trained candidates drive decisions.
        starts=[cheapest, rank_prefix(kmin),
                rank_prefix(max(kmin,min(int(starting_features),kmax))),rank_prefix(kmax)]
        for selected in starts:
            evaluate(selected)
        if cache:
            # Explore from the strongest observed quality, then obtain minimum
            # cost among ALL evaluated quality-sufficient candidates.
            current=max(cache.values(),key=lambda r:(r[1],-r[2],tuple(-j for j in r[0])))
            additions=0;swaps=0
            while len(cache)<max_candidate_trainings and additions+swaps<max_additions+max_swaps:
                selected=set(current[0]);candidates=[]
                if additions<max_additions and len(selected)<kmax:
                    for j in rank:
                        j=int(j)
                        if j not in selected and current[2]+costs[j]<=budget+TOL:
                            candidates.append(('add',tuple(sorted(selected|{j})),j))
                if swaps<max_swaps:
                    absent=[int(j) for j in rank if int(j) not in selected][:max(2,candidate_batch)]
                    remove=sorted(selected,key=lambda j:(-costs[j],rankpos[j],j))[:max(2,candidate_batch)]
                    for j in absent:
                        for old in remove:
                            trial=(selected-{old})|{j}
                            if sum(costs[t] for t in trial)<=budget+TOL:
                                candidates.append(('swap',tuple(sorted(trial)),j))
                scored=[]
                for move,key,j in candidates:
                    if len(cache)>=max_candidate_trainings:break
                    row=evaluate(key)
                    if row is None:continue
                    delta=row[1]-current[1]
                    if delta>TOL:
                        # Eq34 relative gain per cost (for swaps: incoming
                        # feature cost; still heuristic for negative net cost).
                        scored.append((delta/float(costs[j]),delta,-row[2],row[0],move,row))
                if not scored:break
                scored.sort(reverse=True)
                _,_,_,_,move,current=scored[0]
                if move=='add':additions+=1
                else:swaps+=1
            # Prune any sufficient candidate using actually retrained removals.
            current=best_good
            while current is not None and len(cache)<max_candidate_trainings and len(current[0])>kmin:
                trial_rows=[]
                for j in sorted(current[0],key=lambda j:(-costs[j],rankpos[j],j)):
                    if len(cache)>=max_candidate_trainings:break
                    trial=evaluate(set(current[0])-{j})
                    if trial is not None and trial[1]+TOL>=target:trial_rows.append(trial)
                if not trial_rows:break
                current=min(trial_rows,key=lambda r:(r[2],-r[1],r[0]))

    policy={**common,'resource_feasible':True,
        'candidate_trainings':len(cache),'selector_candidate_trainings':len(cache),
        'training_seconds':train_sec,'selector_seconds':time.perf_counter()-began,
        'search_type':'exhaustive' if exhaustive else 'bounded_heuristic',
        'quality_met':bool(best_good),'skip_update':not bool(best_good),
        'globally_optimal':bool(exhaustive and best_good is not None),
        'searched_all_cardinality_subsets':exhaustive,
        'best_diagnostic_quality':None if best_any is None else best_any[1],
        'best_diagnostic_cost':None if best_any is None else best_any[2],
        'stop_reason':stop}
    if best_good is None:
        status='quality_infeasible_in_exhaustive_tested_space' if exhaustive else 'quality_unmet_bounded_search'
        return None,None,{**policy,'status':status,
            'infeasible_proven_for_fixed_evaluation':bool(exhaustive),
            'selected_features':0,'selected_cost':None,'achieved_quality':None}
    key,q,c,state=best_good
    mask=np.zeros(d,dtype=bool);mask[list(key)]=True
    return mask,state,{**policy,
        'status':'selection_quality_sufficient_exact' if exhaustive else 'selection_quality_sufficient_bounded',
        'infeasible_proven_for_fixed_evaluation':False,
        'selected_features':len(key),'selected_cost':c,'achieved_quality':q,
        'selection_quality_deficit':max(0.,target-q)}


def certify_once(mask,state,policy,certifier):
    """One independent certification gate. Do not tune or retry using cert split.

    certifier(mask,state)->F1 on disjoint client certification data.
    """
    if mask is None or state is None:
        return None,None,{**policy,'certification_status':'not_applicable_skip_update'}
    q=float(certifier(mask,state))
    if not np.isfinite(q) or not 0<=q<=1:raise ValueError('Invalid certification quality')
    if q+TOL<float(policy['target']):
        return None,None,{**policy,'certification_status':'certification_failed_skip_update',
            'certification_quality':q,'certification_quality_met':False,'skip_update':True}
    return mask,state,{**policy,'certification_status':'certification_passed',
        'certification_quality':q,'certification_quality_met':True,'skip_update':False}
