"""Deterministic exact CPU evaluator used identically by all search methods."""
from dataclasses import dataclass, asdict
from collections import OrderedDict
from math import comb, log10, log
from fractions import Fraction
import numpy as np
from .gf2 import nullspace, span_array, weight_histogram, minimum_weight_basis, SPAN_DIMENSION_LIMIT
from .decoder import logical_failure
from .failure import truncated_failure
from .components import trivial_component_count


@dataclass(frozen=True)
class Metrics:
    ax: tuple
    az: tuple
    d: int
    dx: int
    dz: int
    multiplicity: int
    check_total: int
    check_max: int
    check_mean: float
    raw_rref_total: int
    raw_rref_max: int
    f_protect: float
    f_check: float
    spectrum_score: float
    perlin_energy: float
    gx: tuple
    gz: tuple
    p_L_reference: float | None = None
    trivial_components: int = 0
    f_coeff: tuple = ()
    p_hat: float | None = None
    p_hat_upper: float | None = None
    tail: float | None = None

    @property
    def objectives(self):
        return self.f_protect, self.f_check

    def as_dict(self):
        return asdict(self)


class Evaluator:
    def __init__(self, n, rx, rz, W=4, p_ref=0.05, basis_mode="minimum", cache_size=8192,
                 protection_mode="spectrum", decoder_p=0.01, online_decoder_limit=14,
                 truncation_weight=4):
        if not 1 <= W <= n or not 0 < p_ref < 0.5:
            raise ValueError("Invalid W or p_ref")
        if basis_mode not in {"minimum", "raw_rref"}:
            raise ValueError("Unknown basis mode")
        if protection_mode not in {"spectrum","decoded","truncated"}:
            raise ValueError("Unknown protection mode")
        if not 1 <= truncation_weight <= n:
            raise ValueError("Invalid truncation weight")
        if not 2 <= online_decoder_limit <= 20:
            raise ValueError("Online decoder limit must be between 2 and 20")
        if protection_mode=="decoded" and n>online_decoder_limit:
            raise ValueError("Per-step exact decoding exceeds the configured CPU limit")
        if not 0<decoder_p<0.5:
            raise ValueError("Invalid decoder_p")
        if max(n-rx, n-rz, rx, rz) > SPAN_DIMENSION_LIMIT:
            raise ValueError(f"Exact evaluator requires enumeration dimensions <= {SPAN_DIMENSION_LIMIT}")
        self.n, self.rx, self.rz = n, rx, rz
        self.truncation_weight = truncation_weight
        self.W, self.p_ref, self.basis_mode = W, p_ref, basis_mode
        self.protection_mode,self.decoder_p=protection_mode,decoder_p
        # Exact rational p for integer-mass decisions in the truncated decoder.
        fraction=Fraction(decoder_p).limit_denominator(10**6)
        self._p_num,self._p_den=fraction.numerator,fraction.denominator
        self.online_decoder_limit=online_decoder_limit
        q = p_ref / (1-p_ref)
        self.beta = np.array([0.] + [q ** (w-W) for w in range(1, n+1)])
        self.normalizer = log10(1 + 2*sum(comb(n,w)*q**(w-W) for w in range(1,W+1)))
        self.cache, self.cache_size = OrderedDict(), cache_size
        self.queries = self.computations = self.cache_hits = 0

    def __call__(self, code):
        if (code.n, len(code.hx), len(code.hz)) != (self.n, self.rx, self.rz):
            raise ValueError("Code has incorrect n or subgroup ranks")
        self.queries += 1
        if code.key in self.cache:
            self.cache_hits += 1
            self.cache.move_to_end(code.key)
            return self.cache[code.key]
        self.computations += 1
        sx, sz = span_array(code.hx), span_array(code.hz)
        # Nested spaces give an exact spectrum without individual membership tests.
        ax = weight_histogram(span_array(nullspace(code.hz, code.n)),code.n) - weight_histogram(sx,code.n)
        az = weight_histogram(span_array(nullspace(code.hx, code.n)),code.n) - weight_histogram(sz,code.n)
        if np.any(ax < 0) or np.any(az < 0) or ax[0] or az[0]:
            raise AssertionError("Invalid nested-space logical spectrum")
        dx, dz = int(np.flatnonzero(ax)[0]), int(np.flatnonzero(az)[0])
        d = min(dx, dz)
        m = int(ax[d] + az[d])
        gx, gz = minimum_weight_basis(code.hx), minimum_weight_basis(code.hz)
        weights = [v.bit_count() for v in (*gx, *gz)]
        raw = [v.bit_count() for v in (*code.hx, *code.hz)]
        selected = weights if self.basis_mode == "minimum" else raw
        total, maximum = sum(selected), max(selected)
        score = float(np.dot((ax+az)[1:self.W+1], self.beta[1:self.W+1]))
        p_L=None
        f_protect=log10(1+score)/self.normalizer
        extra={}
        if self.protection_mode=="decoded":
            p_L=logical_failure(code,[self.decoder_p])[0]["p_L"]
            upper=1-(1-self.decoder_p)**(2*code.n)
            f_protect=log10(1+p_L/self.decoder_p**2)/log10(1+upper/self.decoder_p**2)
        elif self.protection_mode=="truncated":
            t=truncated_failure(code,W=self.truncation_weight,p_num=self._p_num,p_den=self._p_den)
            upper=1-(1-self.decoder_p)**(2*code.n)
            f_protect=log10(1+t["p_hat"]/self.decoder_p**2)/log10(1+upper/self.decoder_p**2)
            extra=dict(f_coeff=t["F"],p_hat=t["p_hat"],p_hat_upper=t["upper"],tail=t["tail"])
        metric = Metrics(tuple(map(int,ax)),tuple(map(int,az)),d,dx,dz,m,total,maximum,
                         total/(self.rx+self.rz),sum(raw),max(raw),
                         f_protect,total/(code.n*(self.rx+self.rz)),
                         score,log(m)/log(1000)-d,gx,gz,p_L,
                         trivial_components=trivial_component_count(code),**extra)
        self.cache[code.key] = metric
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return metric
