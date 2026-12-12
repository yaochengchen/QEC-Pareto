import unittest
import numpy as np
from qecpareto.code import CSSCode, random_css, steane, perlin_20_4_4
from qecpareto.gf2 import rref,nullspace,span_array,minimum_weight_basis
from qecpareto.evaluate import Evaluator
from qecpareto.pareto import dominates,hypervolume
from qecpareto.decoder import sector_failure, minimum_weight_sector_failure
from qecpareto.verify import brute_spectrum,exhaustive_basis_cost,explicit_sector_failure,dense_rank


class Correctness(unittest.TestCase):
    def test_cnot_involution_and_ranks(self):
        rng=np.random.default_rng(902)
        for n in (6,7,12,16,20):
            rx=(n-2)//2;rz=n-2-rx
            code=random_css(n,rx,rz,rng)
            for _ in range(80):
                a,b=map(int,rng.choice(n,2,replace=False))
                changed=code.cnot(a,b)
                self.assertEqual(changed.cnot(a,b),code)
                self.assertEqual(changed.k,code.k)
                self.assertEqual(dense_rank(changed.hx,n),rx)
                self.assertEqual(dense_rank(changed.hz,n),rz)
                code=changed

    def test_full_spectrum_independent_error_loop(self):
        rng=np.random.default_rng(777)
        for n,rx,rz in ((6,2,2),(7,3,3),(9,4,4),(12,5,5)):
            evaluator=Evaluator(n,rx,rz)
            for _ in range(10):
                c=random_css(n,rx,rz,rng);m=evaluator(c)
                ax,az=brute_spectrum(c)
                self.assertEqual((m.ax,m.az),(ax,az))
                self.assertEqual(sum(m.ax),(1 << (n-rz))-(1 << rx))

    def test_nullspace_orthogonality(self):
        for n in range(3,12):
            rng=np.random.default_rng(n)
            rows=[int(x) for x in rng.integers(1,1 << n,size=n//2)]
            ns=nullspace(rows,n)
            self.assertEqual(len(ns),n-len(rref(rows)))
            self.assertTrue(all((v&h).bit_count()%2==0 for v in ns for h in rows))

    def test_matroid_greedy_exhaustive_bases(self):
        rng=np.random.default_rng(104)
        for _ in range(20):
            c=random_css(7,3,3,rng)
            for rows in (c.hx,c.hz):
                chosen=minimum_weight_basis(rows)
                self.assertEqual((sum(v.bit_count() for v in chosen),max(v.bit_count() for v in chosen)),
                                 exhaustive_basis_cost(rows,7))
                self.assertEqual(rref(chosen),rref(rows))

    def test_basis_invariance(self):
        c=steane();e=Evaluator(7,3,3)
        d=CSSCode(7,(c.hx[0]^c.hx[1],c.hx[1],c.hx[2]),c.hz)
        self.assertEqual(c,d);self.assertEqual(e(c),e(d))

    def test_steane_and_published_code(self):
        m=Evaluator(7,3,3)(steane())
        self.assertEqual((m.d,m.dx,m.dz,m.multiplicity,m.check_total,m.check_max),(3,3,3,14,24,4))
        self.assertEqual(m.ax,(0,0,0,7,0,0,0,1))
        p=perlin_20_4_4();m=Evaluator(20,8,8)(p)
        self.assertEqual((p.k,m.d),(4,4))

    def test_decoder_independent_explicit_cosets(self):
        rng=np.random.default_rng(73)
        for c in [steane(),*(random_css(6,2,2,rng) for _ in range(6))]:
            for pauli in ("X","Z"):
                result=sector_failure(c,pauli,[0.,0.01,0.05])
                for p,val in zip([0.,0.01,0.05],result):
                    self.assertAlmostEqual(val,explicit_sector_failure(c,pauli,p),places=12)

    def test_minimum_weight_lookup_is_valid_and_not_better_than_dml(self):
        rng=np.random.default_rng(1701)
        for c in [steane(),*(random_css(8,3,3,rng) for _ in range(4))]:
            for pauli in ("X","Z"):
                dml=sector_failure(c,pauli,[0.,0.01,0.05])
                lookup=minimum_weight_sector_failure(c,pauli,[0.,0.01,0.05])
                self.assertAlmostEqual(lookup[0],0.,places=15)
                self.assertTrue(all(a <= b + 1e-12 for a,b in zip(dml,lookup)))

    def test_decoded_objective_matches_independent_oracle(self):
        c=steane();m=Evaluator(7,3,3,protection_mode="decoded")(c)
        a=explicit_sector_failure(c,"X",0.01);b=explicit_sector_failure(c,"Z",0.01)
        self.assertAlmostEqual(m.p_L_reference,1-(1-a)*(1-b),places=12)
        self.assertGreater(m.f_protect,0);self.assertLess(m.f_protect,1)

    def test_pareto_hv(self):
        self.assertTrue(dominates((1,1),(1,2)))
        self.assertFalse(dominates((1,1),(1,1)))
        self.assertAlmostEqual(hypervolume([(0.2,0.7),(0.5,0.3)],(1,1)),0.44)
        self.assertAlmostEqual(hypervolume([(0.2,0.7),(0.5,0.3),(0.8,0.8)],(1,1)),0.44)

    def test_invalid_code_rejected(self):
        with self.assertRaises(ValueError):CSSCode(5,(1,),(1,))
        with self.assertRaises(ValueError):CSSCode(5,(1 << 5,),(2,))


if __name__=="__main__":
    unittest.main()
