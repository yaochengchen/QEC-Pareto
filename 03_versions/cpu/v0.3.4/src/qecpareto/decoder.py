"""Exact degenerate maximum-likelihood CSS decoder for independent X/Z BSC.

Uses all 2^n error patterns per sector. This is an offline validation oracle,
not a circuit-level decoder and not a depolarizing-channel calculation.
"""
import numpy as np


def sector_failure(code, pauli, p_values):
    if code.n > 20:
        raise ValueError("Exact offline decoder restricted to n <= 20")
    if any(not 0 <= p < 0.5 for p in p_values):
        raise ValueError("BSC probabilities must be in [0,0.5)")
    stabilizers, checks = (code.hx,code.hz) if pauli == "X" else (code.hz,code.hx)
    if pauli not in {"X","Z"}:
        raise ValueError("Sector must be X or Z")
    errors = np.arange(1 << code.n,dtype=np.uint64)
    remainder = errors.copy()
    for row in stabilizers:
        pivot = np.uint64(row & -row)
        remainder ^= np.where(remainder & pivot,np.uint64(row),np.uint64(0))
    reps, inverse = np.unique(remainder,return_inverse=True)
    weights = np.bitwise_count(errors).astype(np.int64)
    # Histograms for EACH stabilizer coset, including detectable syndromes.
    labels = inverse*(code.n+1)+weights
    counts = np.bincount(labels,minlength=len(reps)*(code.n+1)).reshape(len(reps),code.n+1)
    syndromes = np.zeros(len(reps),dtype=np.int64)
    for j,row in enumerate(checks):
        syndromes |= (np.bitwise_count(reps & np.uint64(row)).astype(np.int64)&1) << j
    ws = np.arange(code.n+1)
    values = []
    for p in p_values:
        mass = counts @ (p**ws * (1-p)**(code.n-ws))
        best = np.zeros(1 << len(checks))
        np.maximum.at(best,syndromes,mass)
        values.append(float(np.clip(1-best.sum(),0,1)))
    return values


def logical_failure(code, p_values):
    x,z = sector_failure(code,"X",p_values),sector_failure(code,"Z",p_values)
    return [{"p_X":p,"p_Z":p,"p_L_X":a,"p_L_Z":b,"p_L":1-(1-a)*(1-b),
             "channel":"independent X/Z Bernoulli per qubit", "decoder":"exact degenerate ML"}
            for p,a,b in zip(p_values,x,z)]


def minimum_weight_sector_failure(code, pauli, p_values):
    """Failure probability of a deterministic minimum-weight lookup decoder.

    For each measured syndrome, the decoder selects the lowest-Hamming-weight
    physical error (integer order breaks ties) and applies that correction.
    Success therefore means that the actual error and selected correction differ
    by a stabilizer.  Probability evaluation remains exact over all ``2**n``
    errors; only the decoding rule is non-ML.
    """
    if code.n > 20:
        raise ValueError("Exact offline decoder restricted to n <= 20")
    if any(not 0 <= p < 0.5 for p in p_values):
        raise ValueError("BSC probabilities must be in [0,0.5)")
    stabilizers, checks = (code.hx,code.hz) if pauli == "X" else (code.hz,code.hx)
    if pauli not in {"X","Z"}:
        raise ValueError("Sector must be X or Z")
    errors = np.arange(1 << code.n,dtype=np.uint64)
    remainder = errors.copy()
    for row in stabilizers:
        pivot = np.uint64(row & -row)
        remainder ^= np.where(remainder & pivot,np.uint64(row),np.uint64(0))
    reps, inverse = np.unique(remainder,return_inverse=True)
    weights = np.bitwise_count(errors).astype(np.int64)
    labels = inverse*(code.n+1)+weights
    counts = np.bincount(labels,minlength=len(reps)*(code.n+1)).reshape(len(reps),code.n+1)
    error_syndromes = np.zeros(len(errors),dtype=np.int64)
    for j,row in enumerate(checks):
        error_syndromes |= (np.bitwise_count(errors & np.uint64(row)).astype(np.int64)&1) << j
    chosen = np.full(1 << len(checks),-1,dtype=np.int64)
    order = sorted(range(len(errors)),key=lambda index:(int(weights[index]),index))
    for index in order:
        syndrome = int(error_syndromes[index])
        if chosen[syndrome] < 0:
            chosen[syndrome] = int(inverse[index])
    if np.any(chosen < 0):
        raise AssertionError("Every syndrome must have a lookup correction")
    ws = np.arange(code.n+1)
    values = []
    for p in p_values:
        mass = counts @ (p**ws * (1-p)**(code.n-ws))
        values.append(float(np.clip(1-mass[chosen].sum(),0,1)))
    return values


def minimum_weight_logical_failure(code, p_values):
    x = minimum_weight_sector_failure(code,"X",p_values)
    z = minimum_weight_sector_failure(code,"Z",p_values)
    return [{"p_X":p,"p_Z":p,"p_L_X":a,"p_L_Z":b,"p_L":1-(1-a)*(1-b),
             "channel":"independent X/Z Bernoulli per qubit",
             "decoder":"deterministic minimum-weight syndrome lookup"}
            for p,a,b in zip(p_values,x,z)]
