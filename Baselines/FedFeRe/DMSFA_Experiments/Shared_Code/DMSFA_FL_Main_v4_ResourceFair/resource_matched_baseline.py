"""Reproducible client-round RF importance prefix under DMSFA hard budgets.

Global RF rank comes from pooled client TRAIN only. The prefix follows that rank,
accepting each feature if it fits the local budget, up to kmax. This baseline
shares mask-aware aggregation with DMSFA (same effective representational mask).
It does not use validation, certification, or held-out test labels for selection.
"""
from __future__ import annotations
import numpy as np


def select_ranked_budget_mask(rank,costs,budget,*,kmin=6,kmax=39):
    rank=np.asarray(rank,dtype=int); costs=np.asarray(costs,dtype=float)
    d=len(costs)
    if d==0 or len(rank)!=d or set(rank.tolist())!=set(range(d)):
        raise ValueError('rank must be a permutation of feature indices')
    if not np.isfinite(costs).all() or (costs<=0).any():
        raise ValueError('feature costs must be positive finite values')
    if not np.isfinite(budget) or budget<0 or not (1<=kmin<=kmax<=d):
        raise ValueError('invalid budget or k bounds')
    mask=np.zeros(d,dtype=bool); used=0.
    for j in rank:
        if mask.sum()>=kmax:break
        if used+costs[j]<=budget+1e-9:
            mask[j]=True; used+=float(costs[j])
    if int(mask.sum())<kmin:
        return None
    if used>budget+1e-8:raise AssertionError('Resource cap exceeded')
    return mask
