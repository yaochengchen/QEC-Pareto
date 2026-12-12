"""Exact syndrome/coset diagnostics, separating logical counts from failures."""
import numpy as np


def coset_table(code, pauli):
    if code.n>20 or pauli not in {"X","Z"}:
        raise ValueError("Exact diagnostic supports X/Z sectors and n <= 20")
    stab,checks=(code.hx,code.hz) if pauli=="X" else (code.hz,code.hx)
    errors=np.arange(1 << code.n,dtype=np.uint64)
    reduced=errors.copy()
    for row in stab:
        reduced ^= np.where(reduced & np.uint64(row & -row),np.uint64(row),np.uint64(0))
    reps,inverse=np.unique(reduced,return_inverse=True)
    weights=np.bitwise_count(errors).astype(np.int64)
    counts=np.bincount(inverse*(code.n+1)+weights,
                       minlength=len(reps)*(code.n+1)).reshape(len(reps),code.n+1)
    syndromes=np.zeros(len(reps),dtype=np.int64)
    for j,row in enumerate(checks):
        syndromes |= (np.bitwise_count(reps & np.uint64(row)).astype(np.int64)&1) << j
    return reps,counts,syndromes


def sector_diagnostic(code,pauli,p_values):
    reps,counts,syndromes=coset_table(code,pauli)
    if any(not 0<p<.5 for p in p_values):raise ValueError("Invalid p")
    ws=np.arange(code.n+1)
    blocks=[np.flatnonzero(syndromes==s) for s in range(1 << len(code.hz if pauli=="X" else code.hx))]
    # For q=p/(1-p) -> 0, lexicographically largest count polynomial wins.
    near_zero_winners=[max(map(int,indices),key=lambda j:tuple(counts[j])) for indices in blocks]
    near_zero_failed=counts.sum(axis=0)-counts[near_zero_winners,:].sum(axis=0)
    low_count=counts[:,:3].sum(axis=1)
    low_summary=[]
    for s,indices in enumerate(blocks):
        active=indices[low_count[indices]>0]
        if not len(active):continue
        # Pairs of distinct stabilizer cosets with the same syndrome.
        masses=low_count[active]
        edges=int((int(masses.sum())**2-int(np.dot(masses,masses)))//2)
        low_summary.append({"syndrome":s,"errors_weight_le_2":int(masses.sum()),
                            "active_cosets":len(active),"competing_pairs":edges,
                            "coset_weight_0_1_2_counts":counts[active,:3].tolist()})
    points=[]
    for p in p_values:
        probability=p**ws*(1-p)**(code.n-ws)
        masses=counts@probability
        winners=[int(indices[np.argmax(masses[indices])]) for indices in blocks]
        success_counts=counts[winners,:].sum(axis=0)
        total_counts=counts.sum(axis=0)
        failed_counts=total_counts-success_counts
        failures=[]
        for s,indices in enumerate(blocks):
            winner=winners[s]
            losers=counts[indices,:].sum(axis=0)-counts[winner,:]
            failures.append({"syndrome":s,"winner_coset_rep":int(reps[winner]),
                             "failure_mass":float(losers@probability),
                             "failure_count_weight_2":int(losers[2]),
                             "winner_weight_counts":counts[winner].tolist()})
        failure=float(failed_counts@probability)
        assert abs(failure-(1-float(masses[winners].sum())))<2e-12
        points.append({"p":p,"failure":failure,"failed_error_counts_by_weight":failed_counts.tolist(),
                       "failed_counts_equal_near_zero":bool(np.array_equal(failed_counts,near_zero_failed)),
                       "failure_mass_by_weight":(failed_counts*probability).tolist(),
                       "winner_coset_reps":[int(reps[j]) for j in winners],
                       "syndrome_failure_contributions":failures})
    return {"pauli":pauli,"coset_count":len(reps),"syndrome_count":len(blocks),
            "near_zero_failed_error_counts_by_weight":near_zero_failed.tolist(),
            "low_weight_competition":low_summary,
            "ambiguous_syndromes_weight_le_2":sum(s["active_cosets"]>1 for s in low_summary),
            "low_weight_competing_pairs":sum(s["competing_pairs"] for s in low_summary),
            "multiple_low_weight_errors_same_coset":int(sum(max(0,int(x)-1) for x in low_count)),
            "points":points}
