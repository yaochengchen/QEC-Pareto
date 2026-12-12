from dataclasses import dataclass
import numpy as np
from .gf2 import rref, nullspace, insert_independent


@dataclass(frozen=True)
class CSSCode:
    n: int
    hx: tuple
    hz: tuple

    def __post_init__(self):
        if not 2 <= self.n <= 64:
            raise ValueError("Rows are 64-bit integers: 2 <= n <= 64; exact dimensions are guarded in Evaluator")
        hx, hz = rref(self.hx), rref(self.hz)
        if any(x < 0 or x >= 1 << self.n for x in (*hx, *hz)):
            raise ValueError("Row outside n-bit range")
        if any((x & z).bit_count() & 1 for x in hx for z in hz):
            raise ValueError("HX HZ^T != 0 over GF(2)")
        if len(hx) + len(hz) >= self.n:
            raise ValueError("This prototype requires k >= 1")
        object.__setattr__(self, "hx", hx)
        object.__setattr__(self, "hz", hz)

    @property
    def k(self):
        return self.n - len(self.hx) - len(self.hz)

    @property
    def key(self):
        return self.n, self.hx, self.hz

    def cnot(self, control, target):
        if control == target or min(control, target) < 0 or max(control, target) >= self.n:
            raise ValueError("Invalid CNOT qubits")
        # X target ^= X control; Z control ^= Z target.
        hx = tuple(x ^ (((x >> control) & 1) << target) for x in self.hx)
        hz = tuple(z ^ (((z >> target) & 1) << control) for z in self.hz)
        return CSSCode(self.n, hx, hz)

    def mutate(self, rng, moves=1):
        code = self
        for _ in range(moves):
            a = int(rng.integers(self.n))
            b = int(rng.integers(self.n-1))
            b += b >= a
            code = code.cnot(a, b)
        return code

    def as_dict(self):
        def strings(rows):
            return ["".join(str((v >> j) & 1) for j in range(self.n)) for v in rows]
        return {"n": self.n, "k": self.k, "hx_int": list(self.hx), "hz_int": list(self.hz),
                "HX": strings(self.hx), "HZ": strings(self.hz),
                "bit_convention": "leftmost displayed column = qubit 0 = least significant bit"}

    @classmethod
    def from_dict(cls, obj):
        return cls(obj["n"], tuple(obj["hx_int"]), tuple(obj["hz_int"]))


def random_css(n, rx, rz, rng):
    """Uniform CSS row-space pair at fixed ranks.

    Sample a uniform ordered independent HX basis; then a uniform ordered
    independent HZ basis inside ker(HX). Each row space has the same number
    of ordered bases, so canonical row-space pairs are uniform.
    """
    if rx < 1 or rz < 1 or rx + rz >= n:
        raise ValueError("Require positive ranks and k >= 1")
    pivots, hx = {}, []
    while len(hx) < rx:
        x = int(rng.integers(1, 1 << n))
        if insert_independent(x, pivots):
            hx.append(x)
    kernel = nullspace(hx, n)
    pivots, hz = {}, []
    while len(hz) < rz:
        c = int(rng.integers(1, 1 << len(kernel)))
        z = 0
        for j, v in enumerate(kernel):
            if (c >> j) & 1:
                z ^= v
        if insert_independent(z, pivots):
            hz.append(z)
    return CSSCode(n, tuple(hx), tuple(hz))


def sparse_css(n, rx, rz, rng, walk=None):
    """Sparse initial code: the trivial code HX=[I|0], HZ=[0|I|0] followed by a
    random CNOT walk of ``walk`` steps (default 4n).  Every CSS code with these
    ranks is CNOT-equivalent to the trivial code, so this samples the same
    space as ``random_css`` but starts from low B_* (and usually low d)."""
    if rx < 1 or rz < 1 or rx + rz >= n:
        raise ValueError("Require positive ranks and k >= 1")
    code = CSSCode(n, tuple(1 << j for j in range(rx)), tuple(1 << (rx + j) for j in range(rz)))
    return code.mutate(rng, moves=4 * n if walk is None else int(walk))


def from_pauli_strings(x_strings, z_strings):
    n = len(x_strings[0])
    if any(len(s) != n for s in (*x_strings, *z_strings)):
        raise ValueError("Inconsistent row lengths")
    def bits(s, pauli):
        if set(s) - {"_", pauli}:
            raise ValueError("Expected pure CSS Pauli strings")
        return sum(1 << j for j, c in enumerate(s) if c == pauli)
    return CSSCode(n, tuple(bits(s, "X") for s in x_strings),
                   tuple(bits(s, "Z") for s in z_strings))


def steane():
    h = (0b1010101, 0b1100110, 0b1111000)
    return CSSCode(7, h, h)


def perlin_20_4_4():
    """Appendix F.1 of arXiv:2607.19574v1, CC BY 4.0; attributed in data/README.md."""
    x = ("__XX_X_______XX___X_", "_X_________X__X_XXX_", "X_______X___X_X___XX",
         "___X_X_X_XXX_____XX_", "____X_X__XX___X___X_", "_____XXX_X_X_X_XX___",
         "X__XXX_X_X_____X___X", "____X_XXX______XXX_X")
    z = ("___ZZ_Z______ZZ___Z_", "_Z______Z___Z_Z__ZZ_", "Z__________Z__Z_Z_ZZ",
         "__Z__Z___ZZ___Z___Z_", "_Z_____ZZZZZ___Z___Z", "Z_ZZ_____Z___ZZZZ___",
         "_ZZZ__ZZ_Z_____Z_Z__", "_Z___Z___Z_____ZZZZZ")
    return from_pauli_strings(x, z)
