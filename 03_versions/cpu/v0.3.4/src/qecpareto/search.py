"""CPU searches with an identical evaluator, proposal operator and query budget.

Decomposition SA is a standard multiobjective construction, not claimed as a
new optimizer. The paper contribution under test is the design formulation.
"""
from dataclasses import dataclass
import math, time
import numpy as np
from .code import random_css, sparse_css
from .pareto import Archive, hypervolume, ranks_and_crowding


METHODS = ("random", "distance_sa", "perlin_sa", "weighted_sum_sa", "pareto_sa", "epsilon_sa", "nsga2_mutation",
           "signal_sa")
SIGNALS = ("truncated", "distance", "perlin")


def reliability_signal(metric, signal, n):
    """Reliability search signal mapped to [0, 1] (0 = best) for the signal ablation.

    truncated: the evaluator's normalised truncated-DML failure (f_protect).
    distance:  1 - (d - 1)/(n - 1), the pure distance objective of distance-SA.
    perlin:    (log m / log 1000 - d + n - 1)/n, the (d, m) energy of Perlin et al.
    The distance and perlin maps have the same step 1/(n-1) per unit of d.
    """
    if signal == "truncated":
        return metric.f_protect
    if signal == "distance":
        return 1.0 - (metric.d - 1) / (n - 1)
    if signal == "perlin":
        return (metric.perlin_energy + n - 1) / n
    raise ValueError("Unknown signal")


@dataclass
class SearchResult:
    archive: Archive
    protected: Archive
    bank: list
    trace: list
    summary: dict
    application: Archive | None = None


def target_temperature(positive_deltas, target, fallback=0.01):
    a = np.array([x for x in positive_deltas if x > 1e-14])
    if not len(a):
        return fallback
    low,high = 1e-12,max(1.,float(a.max())*100)
    for _ in range(40):
        mid = (low+high)/2
        if float(np.exp(-a/mid).mean()) < target:
            low = mid
        else:
            high = mid
    return (low+high)/2


def violation(metric, distance_floor=3, check_weight_cap=None, logical_components=True):
    """Integer sum of distance, bottleneck and zero-logical-component violations.

    ``logical_components`` requires every coordinate component of the code to
    encode at least one logical qubit (no frozen qubits, no stabilizer-state
    factors); metrics without the field count as satisfying it.
    """
    return max(0,distance_floor-metric.d)+(
        max(0,metric.check_max-check_weight_cap) if check_weight_cap is not None else 0)+(
        getattr(metric,"trivial_components",0) if logical_components else 0)


def constraint_ranks(metrics, distance_floor=3, check_weight_cap=None, logical_components=True):
    """Pareto ranks within equal constraint violation, including the feasible set."""
    violations=[violation(m,distance_floor,check_weight_cap,logical_components) for m in metrics]
    rank,crowd=np.zeros(len(metrics),dtype=int),np.zeros(len(metrics))
    for value in sorted(set(violations)):
        indices=[j for j,v in enumerate(violations) if v==value]
        r,c=ranks_and_crowding([metrics[j] for j in indices])
        rank[indices],crowd[indices]=r,c
    return violations,rank,crowd


def constraint_order(metrics, distance_floor=3, check_weight_cap=None, logical_components=True):
    """Deb-style feasibility priority; objective tie-break at equal violation."""
    violations,rank,crowd=constraint_ranks(metrics,distance_floor,check_weight_cap,logical_components)
    return sorted(range(len(metrics)),key=lambda j:(violations[j],rank[j],-crowd[j],j))


def search(evaluator, method, seed, budget=3000, population=24, chains=9,
           warm_code=None, bank_size=192, distance_floor=3, check_weight_cap=None,
           constraint_mode="archive_only", max_seconds=None, feasibility_repair=False,
           repair_prefix_method="perlin_sa", signal="truncated", penalty_weight=1.0,
           logical_components=True, init="uniform", walk=None):
    if method not in METHODS or budget < population:
        raise ValueError("Unknown method or insufficient budget")
    if signal not in SIGNALS or penalty_weight < 0:
        raise ValueError("Unknown signal or negative penalty")
    if init not in {"uniform", "walk"}:
        raise ValueError("Unknown initialisation")
    if constraint_mode not in {"archive_only","feasibility_first"}:
        raise ValueError("Invalid constraint mode")
    if distance_floor<1 or (check_weight_cap is not None and check_weight_cap<1):
        raise ValueError("Invalid constraint")
    if max_seconds is not None and max_seconds<=0:
        raise ValueError("Invalid time budget")
    if feasibility_repair and (method!="nsga2_mutation" or constraint_mode!="feasibility_first"):
        raise ValueError("Repair is an optional phase of feasible NSGA only")
    if repair_prefix_method not in {"perlin_sa", "distance_sa"}:
        raise ValueError("Unknown repair prefix method")
    rng = np.random.default_rng(seed)
    bank_rng = np.random.default_rng(seed+87123)
    # Exactly the same initial states for all algorithms with the same seed.
    initial_rng = np.random.default_rng(seed+2039)
    sampler = random_css if init == "uniform" else (
        lambda n,rx,rz,rng: sparse_css(n,rx,rz,rng,walk))
    initial = [sampler(evaluator.n,evaluator.rx,evaluator.rz,initial_rng)
               for _ in range(population)]
    if warm_code is not None:
        initial = [warm_code for _ in initial]
    archive,protected,application = Archive(),Archive(),Archive()
    trace,bank,seen = [],[],set()
    best_d = 0
    tick = time.perf_counter()

    def assess(code, accepted=False):
        nonlocal best_d
        m = evaluator(code)
        best_d = max(best_d,m.d)
        archive.add(code,m)
        if m.d >= 3:
            protected.add(code,m)
        if violation(m,distance_floor,check_weight_cap,logical_components)==0:
            application.add(code,m)
        if code.key not in seen:
            seen.add(code.key)
            if len(bank) < bank_size:
                bank.append((code,m))
            else:
                j = int(bank_rng.integers(len(seen)))
                if j < bank_size:
                    bank[j] = (code,m)
        trace.append({"query":len(trace)+1,"f_protect":m.f_protect,"f_check":m.f_check,
                      "d":m.d,"multiplicity":m.multiplicity,"check_total":m.check_total,
                      "B_min":sum(v.bit_count() for v in (*m.gx,*m.gz)),
                      "B_rref":m.raw_rref_total,
                      "check_max":m.check_max,"accepted":int(accepted),
                      "p_L_reference":m.p_L_reference,
                      "A1":m.ax[1]+m.az[1],"A2":m.ax[2]+m.az[2],
                      "A3":m.ax[3]+m.az[3] if code.n>=3 else 0,
                      "A4":m.ax[4]+m.az[4] if code.n>=4 else 0,
                      "constraint_violation":violation(m,distance_floor,check_weight_cap,logical_components),
                      "trivial_components":m.trivial_components,"p_hat":m.p_hat,
                      "F2":m.f_coeff[2] if len(m.f_coeff)>2 else None,
                      "F3":m.f_coeff[3] if len(m.f_coeff)>3 else None,
                      "elapsed_seconds":time.perf_counter()-tick})
        return m

    initial_metrics = [assess(c,True) for c in initial]
    checkpoints = []
    repair_queries=0

    def keep_running():
        return len(trace)<budget and (max_seconds is None or time.perf_counter()-tick<max_seconds)

    def checkpoint(force=False):
        if (force or len(trace) % 100 == 0 or len(trace) == budget) and (
                not checkpoints or checkpoints[-1]['query']!=len(trace)):
            checkpoints.append({"query":len(trace),"hv":hypervolume(archive.points()),
                                "protected_hv":hypervolume(protected.points()),
                                "application_hv":hypervolume(application.points()),
                                "elapsed_seconds":time.perf_counter()-tick,
                                "archive_points":len(archive.items),"best_d":best_d})

    if method == "random":
        while keep_running():
            assess(random_css(evaluator.n,evaluator.rx,evaluator.rz,rng),True)
            checkpoint()
    elif method == "nsga2_mutation":
        codes,metrics = initial,initial_metrics
        if feasibility_repair and not application.items:
            # Identical paid prefix to the named baseline, charged to the same budget.
            def prefix_energy(metric):
                return -metric.d if repair_prefix_method == "distance_sa" else metric.perlin_energy
            order=sorted(range(population),key=lambda j:prefix_energy(initial_metrics[j]))
            starts=[order[j%population] for j in range(chains)]
            repair_c=[initial[j] for j in starts];repair_m=[initial_metrics[j] for j in starts]
            temps=[.03]*chains;histories=[[] for _ in range(chains)];counts=[0]*chains
            visited_c,visited_m=list(initial),list(initial_metrics)
            while keep_running() and not application.items:
                j=(len(trace)-population)%chains
                candidate=repair_c[j].mutate(rng);m=assess(candidate)
                visited_c.append(candidate);visited_m.append(m)
                def repair_energy(metric):
                    return prefix_energy(metric)+(max(0,metric.check_max-check_weight_cap)
                                                  if check_weight_cap is not None else 0)
                delta=repair_energy(m)-repair_energy(repair_m[j]);histories[j].append(delta);counts[j]+=1
                if delta<=0 or rng.random()<math.exp(-min(700.,delta/max(1e-12,temps[j]))):
                    repair_c[j],repair_m[j]=candidate,m;trace[-1]['accepted']=1
                if counts[j]%40==0:
                    progress=(len(trace)-population)/max(1,budget-population)
                    if max_seconds is not None:progress=min(1.,(time.perf_counter()-tick)/max_seconds)
                    target=.25*(.01/.25)**progress
                    temps[j]=math.sqrt(max(1e-12,temps[j]*target_temperature(histories[j],target,temps[j])))
                    histories[j]=[]
                repair_queries+=1;checkpoint()
            selected=constraint_order(visited_m,distance_floor,check_weight_cap,logical_components)[:population]
            codes,metrics=[visited_c[j] for j in selected],[visited_m[j] for j in selected]
        while keep_running():
            rank,crowd = ranks_and_crowding(metrics)
            if constraint_mode=="feasibility_first":
                _,rank,crowd=constraint_ranks(metrics,distance_floor,check_weight_cap,logical_components)
            children,childmetrics = [],[]
            for _ in range(min(population,budget-len(trace))):
                a,b = map(int,rng.integers(len(codes),size=2))
                winner = min((a,b),key=lambda j:(
                    violation(metrics[j],distance_floor,check_weight_cap,logical_components)
                    if constraint_mode=="feasibility_first" else 0,rank[j],-crowd[j],j))
                child = codes[winner].mutate(rng)
                children.append(child)
                childmetrics.append(assess(child))
                checkpoint()
                if not keep_running():
                    break
            joined_c,joined_m = codes+children,metrics+childmetrics
            rank,crowd = ranks_and_crowding(joined_m)
            order=(constraint_order(joined_m,distance_floor,check_weight_cap,logical_components)
                   if constraint_mode=="feasibility_first" else
                   sorted(range(len(joined_c)),key=lambda j:(rank[j],-crowd[j],j)))
            selected = order[:population]
            codes,metrics = [joined_c[j] for j in selected],[joined_m[j] for j in selected]
            # Keep one feasible archive champion as an explicit parent elite.
            if constraint_mode=="feasibility_first" and application.items:
                elite_c,elite_m=min(application.items,key=lambda x:x[1].objectives)
                if elite_c.key not in {c.key for c in codes}:
                    codes[-1],metrics[-1]=elite_c,elite_m
    else:
        # Different fixed preferences share the same legal move and evaluator.
        if method in {"perlin_sa", "distance_sa"}:
            number = chains
            order = sorted(
                range(population),
                key=lambda j: -initial_metrics[j].d if method == "distance_sa" else initial_metrics[j].perlin_energy,
            )
            starts = [order[j % population] for j in range(number)]
        else:
            number = chains
            starts = [int(j) for j in np.linspace(0,population-1,number)]
        codes = [initial[j] for j in starts]
        metrics = [initial_metrics[j] for j in starts]
        preferences = np.linspace(0,1,number)
        temperatures = [0.03]*number
        histories = [[] for _ in range(number)]
        local_counts = [0]*number
        epoch = 40
        def energy(m,j):
            if method == "perlin_sa":
                return m.perlin_energy
            if method == "distance_sa":
                return -m.d
            a = float(preferences[j])
            f,g = m.objectives
            if method == "signal_sa":
                # One kernel, one cost objective, one swapped reliability signal,
                # and the same constraint penalty for every signal.
                return a*reliability_signal(m,signal,evaluator.n)+(1-a)*g+penalty_weight*violation(
                    m,distance_floor,check_weight_cap,logical_components)
            if method == "weighted_sum_sa":
                return a*f+(1-a)*g
            if method == "epsilon_sa":
                return f + 10.0 * max(0.0, g - a) + 0.001 * g
            return max(a*f,(1-a)*g)+0.05*(a*f+(1-a)*g)
        while keep_running():
            j = (len(trace)-population) % number
            candidate = codes[j].mutate(rng)
            m = assess(candidate)
            delta = energy(m,j)-energy(metrics[j],j)
            histories[j].append(delta)
            local_counts[j] += 1
            if delta <= 0 or rng.random() < math.exp(-min(700.,delta/max(1e-12,temperatures[j]))):
                codes[j],metrics[j] = candidate,m
                trace[-1]["accepted"] = 1
            if local_counts[j] % epoch == 0:
                progress = (len(trace)-population)/max(1,budget-population)
                if max_seconds is not None:
                    progress=min(1.,(time.perf_counter()-tick)/max_seconds)
                target = 0.25*(0.01/0.25)**progress
                new_t = target_temperature(histories[j],target,temperatures[j])
                temperatures[j] = math.sqrt(max(1e-12,temperatures[j]*new_t))
                histories[j] = []
            checkpoint()
    checkpoint(force=True)
    elapsed = time.perf_counter()-tick
    result=SearchResult(archive,protected,bank,trace,{
        "method":method,"seed":seed,"n":evaluator.n,"k":evaluator.n-evaluator.rx-evaluator.rz,
        "rx":evaluator.rx,"rz":evaluator.rz,"W":evaluator.W,"p_ref":evaluator.p_ref,
        "basis_mode":evaluator.basis_mode,"budget":budget,"queries":evaluator.queries,
        "protection_mode":evaluator.protection_mode,"decoder_p":evaluator.decoder_p,
        "computations":evaluator.computations,"cache_hits":evaluator.cache_hits,
        "unique_codes":len(seen),"seconds":elapsed,"hv":hypervolume(archive.points()),
        "protected_hv":hypervolume(protected.points()),"archive_points":len(archive.items),
        "application_hv":hypervolume(application.points()),
        "application_points":len(application.items),
        "application_success":bool(application.items),
        "distance_floor":distance_floor,"check_weight_cap":check_weight_cap,
        "constraint_mode":constraint_mode,"max_seconds":max_seconds,
        "feasibility_repair":feasibility_repair,"repair_queries":repair_queries,
        "repair_prefix_method":repair_prefix_method if feasibility_repair else None,
        "signal":signal if method=="signal_sa" else None,
        "init":init,"walk":(4*evaluator.n if walk is None else int(walk)) if init=="walk" else None,
        "penalty_weight":penalty_weight if method=="signal_sa" else None,
        "logical_components":logical_components,
        "truncation_weight":getattr(evaluator,"truncation_weight",None),
        "termination":"time" if len(trace)<budget else "queries",
        "protected_points":len(protected.items),"max_d":best_d,
        "min_B_d_ge_3":min((m.check_total for _,m in protected.items),default=None),
        "min_B_d_ge_4":min((x["check_total"] for x in trace if x["d"]>=4),default=None),
        "checkpoints":checkpoints,
        "initial_population":population,"chains":chains,"warm_start":warm_code is not None,
        "reference_point":[1.01,1.01],
        "archive_policy":"all evaluated candidates, including rejected proposals; one code per objective point",
        "perlin_baseline_status":"inspired implementation; shortened schedule and different warm-start, not a full reproduction"
    })
    result.application=application
    return result
