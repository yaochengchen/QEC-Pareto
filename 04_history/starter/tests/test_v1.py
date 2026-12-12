import unittest
from types import SimpleNamespace
import numpy as np
from qecpareto.code import random_css,steane
from qecpareto.evaluate import Evaluator
from qecpareto.search import search,constraint_order,violation
from qecpareto.decoder import logical_failure
from qecpareto.diagnostics import sector_diagnostic
from qecpareto.verify import explicit_sector_failure,brute_spectrum

class V1Correctness(unittest.TestCase):
    def test_repair_uses_the_same_paid_distance_search_prefix(self):
        common=dict(seed=11,budget=1500)
        baseline=search(Evaluator(10,4,4,protection_mode='decoded'),'perlin_sa',**common)
        repaired=search(Evaluator(10,4,4,protection_mode='decoded'),'nsga2_mutation',
                        constraint_mode='feasibility_first',feasibility_repair=True,**common)
        first=next(i for i,t in enumerate(baseline.trace) if t['d']>=3)+1
        self.assertTrue(repaired.application.items)
        self.assertEqual(repaired.summary['queries'],1500)
        self.assertEqual(repaired.summary['repair_queries'],first-24)
        keys=['d','B_min','p_L_reference','accepted']
        self.assertEqual([[t[k] for k in keys] for t in baseline.trace[:first]],
                         [[t[k] for k in keys] for t in repaired.trace[:first]])

    def test_infeasible_objective_cannot_displace_feasible(self):
        def m(d,w,f):return SimpleNamespace(d=d,check_max=w,objectives=f)
        metrics=[m(2,3,(0.,0.)),m(3,5,(.8,.8)),m(3,6,(.1,.1)),m(1,3,(.01,.01))]
        order=constraint_order(metrics,3,5)
        self.assertEqual(order[0],1)
        self.assertEqual(violation(metrics[2],3,5),1)
        self.assertEqual(order[-1],3)

    def test_diagnostic_failure_counts_against_explicit_oracle(self):
        rng=np.random.default_rng(1002)
        for c in [steane(),*(random_css(10,4,4,rng) for _ in range(3))]:
            for sector in ['X','Z']:
                d=sector_diagnostic(c,sector,[.002,.01,.015])
                for r in d['points']:
                    self.assertAlmostEqual(r['failure'],explicit_sector_failure(c,sector,r['p']),places=12)
                    self.assertTrue(all(x>=0 for x in r['failed_error_counts_by_weight']))

    def test_n14_extension_full_spectrum_error_loop(self):
        c=random_css(14,6,6,np.random.default_rng(14))
        m=Evaluator(14,6,6,protection_mode='decoded')(c)
        self.assertEqual((m.ax,m.az),brute_spectrum(c))
        self.assertAlmostEqual(m.p_L_reference,logical_failure(c,[.01])[0]['p_L'],places=12)
        with self.assertRaises(ValueError):Evaluator(16,6,6,protection_mode='decoded')

    def test_feasible_archive_and_shared_initial_pool(self):
        traces=[]
        for policy in ['archive_only','feasibility_first']:
            result=search(Evaluator(10,4,4,protection_mode='decoded'),'nsga2_mutation',37,budget=120,
                          constraint_mode=policy,check_weight_cap=5)
            self.assertEqual(result.summary['queries'],120)
            for c,m in result.application.items:
                self.assertGreaterEqual(m.d,3);self.assertLessEqual(m.check_max,5)
            traces.append([{k:v for k,v in t.items() if k!='elapsed_seconds'} for t in result.trace[:24]])
        self.assertEqual(*traces)

if __name__=='__main__':unittest.main()
