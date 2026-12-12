"""Two-objective minimization, fixed-reference HV and objective archive."""
import numpy as np


def dominates(a, b):
    return all(x <= y+1e-12 for x,y in zip(a,b)) and any(x < y-1e-12 for x,y in zip(a,b))


class Archive:
    def __init__(self):
        self.items = []  # (code, metrics), one representative per objective point

    def add(self, code, metric):
        f = metric.objectives
        if any(dominates(m.objectives,f) or np.allclose(m.objectives,f,rtol=0,atol=1e-12)
               for _,m in self.items):
            return False
        self.items = [(c,m) for c,m in self.items if not dominates(f,m.objectives)]
        self.items.append((code,metric))
        self.items.sort(key=lambda x: x[1].f_protect)
        return True

    def points(self):
        return [m.objectives for _,m in self.items]


def hypervolume(points, reference=(1.01,1.01)):
    # Sorted strips; also works for dominated input.
    pts = sorted(set(tuple(map(float,p)) for p in points
                     if p[0] < reference[0] and p[1] < reference[1]))
    volume, best_y = 0., float(reference[1])
    for x,y in pts:
        if y < best_y:
            volume += (reference[0]-x)*(best_y-y)
            best_y = y
    return volume


def ranks_and_crowding(metrics):
    f = np.array([m.objectives for m in metrics])
    N = len(f)
    less = np.all(f[:,None,:] <= f[None,:,:]+1e-12,axis=2)
    strict = np.any(f[:,None,:] < f[None,:,:]-1e-12,axis=2)
    dom = less & strict
    remaining = dom.sum(axis=0)
    rank = np.full(N,-1,dtype=int)
    fronts, current = [], np.flatnonzero(remaining == 0).tolist()
    while current:
        level = len(fronts)
        fronts.append(current)
        following = []
        for i in current:
            rank[i] = level
            for j in np.flatnonzero(dom[i]):
                remaining[j] -= 1
                if remaining[j] == 0:
                    following.append(int(j))
        current = following
    crowd = np.zeros(N)
    for front in fronts:
        if len(front) <= 2:
            crowd[front] = np.inf
            continue
        for obj in range(2):
            order = sorted(front,key=lambda j:f[j,obj])
            span = f[order[-1],obj]-f[order[0],obj]
            if span <= 1e-15:
                continue
            crowd[order[0]] = crowd[order[-1]] = np.inf
            for k in range(1,len(order)-1):
                crowd[order[k]] += (f[order[k+1],obj]-f[order[k-1],obj])/span
    return rank,crowd
