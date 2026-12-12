import unittest
import numpy as np
from qecpareto.evaluate import Evaluator
from qecpareto.search import search, reliability_signal, violation
from qecpareto.components import trivial_component_count


class SignalAblation(unittest.TestCase):
    def test_three_signals_share_initial_pool_and_exclude_trivial_components(self):
        traces = []
        for signal in ("truncated", "distance", "perlin"):
            e = Evaluator(12, 5, 5, protection_mode="truncated")
            r = search(e, "signal_sa", 5, budget=400, signal=signal)
            self.assertEqual(r.summary["queries"], 400)
            self.assertEqual(r.summary["signal"], signal)
            for c, m in r.application.items:
                self.assertGreaterEqual(m.d, 3)
                self.assertEqual(m.trivial_components, 0)
                self.assertEqual(trivial_component_count(c), 0)
                self.assertEqual(violation(m), 0)
            traces.append([t["p_hat"] for t in r.trace[:24]])
        self.assertEqual(traces[0], traces[1])
        self.assertEqual(traces[1], traces[2])

    def test_signal_maps_are_monotone_in_the_right_direction(self):
        e = Evaluator(10, 4, 4, protection_mode="truncated")
        r = search(e, "signal_sa", 3, budget=200, signal="truncated")
        ms = [m for _, m in r.archive.items] + [m for _, m in r.bank]
        for m in ms:
            self.assertTrue(0 <= reliability_signal(m, "distance", 10) <= 1)
            self.assertTrue(0 <= reliability_signal(m, "perlin", 10) <= 1.0001)
        better = sorted(ms, key=lambda m: -m.d)
        self.assertLessEqual(reliability_signal(better[0], "distance", 10),
                             reliability_signal(better[-1], "distance", 10))

    def test_legacy_violation_without_component_field(self):
        from types import SimpleNamespace
        m = SimpleNamespace(d=3, check_max=4)
        self.assertEqual(violation(m, 3, None), 0)
        m2 = SimpleNamespace(d=3, check_max=4, trivial_components=2)
        self.assertEqual(violation(m2, 3, None), 2)
        self.assertEqual(violation(m2, 3, None, logical_components=False), 0)


if __name__ == "__main__":
    unittest.main()
