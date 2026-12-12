"""Slow independent oracles: dense GF(2), full error loop, explicit cosets."""
from itertools import combinations
import numpy as np
from .gf2 import minimum_weight_basis, span_array


def dense_rank(rows,n):
    a = [[(int(x)>>j)&1 for j in range(n)] for x in rows]
    pivot = 0
    for col in range(n-1,-1,-1):
        p = next((i for i in range(pivot,len(a)) if a[i][col]),None)
        if p is None:
            continue
        a[pivot],a[p] = a[p],a[pivot]
        for i in range(pivot+1,len(a)):
            if a[i][col]:
                a[i] = [x^y for x,y in zip(a[i],a[pivot])]
        pivot += 1
    return pivot


def slow_span(rows):
    # Independent coefficient loop rather than the vectorized doubling kernel.
    values = set()
    for c in range(1 << len(rows)):
        x = 0
        for j,row in enumerate(rows):
            if (c>>j)&1:
                x ^= row
        values.add(x)
    return values


def brute_spectrum(code):
    sx,sz = slow_span(code.hx),slow_span(code.hz)
    ax,az = [0]*(code.n+1),[0]*(code.n+1)
    for e in range(1,1 << code.n):
        if e not in sx and all((e&z).bit_count()%2==0 for z in code.hz):
            ax[e.bit_count()] += 1
        if e not in sz and all((e&x).bit_count()%2==0 for x in code.hx):
            az[e.bit_count()] += 1
    return tuple(ax),tuple(az)


def exhaustive_basis_cost(rows,n):
    if len(rows)>4:
        raise ValueError("Exhaustive basis oracle restricted to rank <= 4")
    best_sum,best_max = float("inf"),float("inf")
    for chosen in combinations(sorted(slow_span(rows)-{0}),len(rows)):
        if dense_rank(chosen,n)==len(rows):
            ws=[v.bit_count() for v in chosen]
            best_sum = min(best_sum,sum(ws))
            best_max = min(best_max,max(ws,default=0))
    return best_sum,best_max


def explicit_sector_failure(code,pauli,p):
    if code.n>16:
        raise ValueError("Explicit coset oracle is restricted to n <= 16")
    stab,checks = (code.hx,code.hz) if pauli=="X" else (code.hz,code.hx)
    group=slow_span(stab)
    remaining=set(range(1 << code.n))
    syndromemasses={}
    while remaining:
        rep=min(remaining)
        coset={rep^s for s in group}
        remaining-=coset
        syndrome=tuple((rep&row).bit_count()%2 for row in checks)
        mass=sum(p**e.bit_count()*(1-p)**(code.n-e.bit_count()) for e in coset)
        syndromemasses[syndrome]=max(syndromemasses.get(syndrome,0.),mass)
    return 1-sum(syndromemasses.values())


def low_weight_oracle(code,W=4):
    sx,sz=slow_span(code.hx),slow_span(code.hz)
    ax,az=[0]*(W+1),[0]*(W+1)
    witness_x,witness_z=None,None
    for w in range(1,W+1):
        for support in combinations(range(code.n),w):
            e=sum(1 << j for j in support)
            if e not in sx and all((e&z).bit_count()%2==0 for z in code.hz):
                ax[w]+=1
                if witness_x is None:witness_x=e
            if e not in sz and all((e&x).bit_count()%2==0 for x in code.hx):
                az[w]+=1
                if witness_z is None:witness_z=e
    return tuple(ax),tuple(az),witness_x,witness_z


def basis_threshold_certificate(rows,chosen,n):
    """Independent rank-of-weight-threshold certificate for basis optimum."""
    space=sorted(slow_span(rows)-{0})
    rank=dense_rank(rows,n)
    threshold_ranks=[dense_rank([v for v in space if v.bit_count()<=t],n) for t in range(n+1)]
    optimal_sum=sum(rank-threshold_ranks[t] for t in range(n))
    optimal_max=next(t for t in range(n+1) if threshold_ranks[t]==rank)
    assert slow_span(chosen)==slow_span(rows)
    assert sum(v.bit_count() for v in chosen)==optimal_sum
    assert max((v.bit_count() for v in chosen),default=0)==optimal_max
    return {"rank":rank,"rank_at_weight_thresholds":threshold_ranks,
            "certified_minimum_sum":optimal_sum,"certified_minimum_max":optimal_max}
