import unittest

import numpy as np

from benchmark_v2 import MODELS, run_seed
from tsagn import Events
from tsagn_v2 import GraphV2


class GraphV2Tests(unittest.TestCase):
    def setUp(self):
        self.sites = 8
        self.sources = (np.arange(self.sites)[:, None] + np.arange(1, 5)) % self.sites
        self.zero = np.zeros(self.sites)

    def test_signal_gate_is_signed_and_ablated(self):
        x = self.zero.copy()
        x[1] = 0.75
        aligned = GraphV2(self.sources, 9)
        ungated = GraphV2(self.sources, 9, phase=False)
        for graph in (aligned, ungated):
            graph.phase[:2] = 0
            graph.bond[0, 0] = 0.6
            graph.theta[0, 1] = 1
            self.assertAlmostEqual(graph.forecast(x).own[0], 0.45)
            self.assertFalse(graph.forecast(x).features[0, 2:].any())
        aligned.phase[1] = ungated.phase[1] = np.pi / 2
        self.assertAlmostEqual(aligned.forecast(x).own[0], 0)
        self.assertAlmostEqual(ungated.forecast(x).own[0], 0.45)
        aligned.phase[1] = -np.pi
        self.assertAlmostEqual(aligned.forecast(x).own[0], -0.45)

    def _split(self, graph):
        graph.wait[0] = 0
        graph.heat[0] = 0.4
        events = Events()
        graph._divide_and_select(self.zero, events)
        self.assertEqual(events.splits, 1)
        self.assertEqual(graph.trial_left[0], 24)

    def test_mutant_earns_promotion_for_a_product(self):
        graph = GraphV2(self.sources, 9, phase=False)
        graph.cross[0, [1, 3]] = [0.20, -0.18]
        graph.power[0] = 1
        self._split(graph)
        challenger = self.sites
        self.assertFalse(graph.bond[0].any())
        np.testing.assert_array_equal(graph.pair[challenger], [1, 3])
        self.assertEqual(graph.bond[challenger].nonzero()[0].tolist(), [1, 3])
        self.assertEqual(graph.theta[challenger, -1], 0)
        cases = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        for tick in range(graph.rules.trial):
            a, b = cases[tick % len(cases)]
            x, y = self.zero.copy(), self.zero.copy()
            x[self.sources[0, [1, 3]]] = [a, b]
            y[0] = 0.75 * a * b
            f = graph.forecast(x)
            self.assertEqual(f.features[challenger, -1], a * b)
            self.assertEqual(f.features[0, -1], 0)
            events = graph.observe(x, y, f)
            self.assertTrue(np.all(np.abs(f.own) <= 1))
            self.assertTrue(np.all(np.abs(graph.theta) <= 2))
            self.assertTrue(np.all((0 <= graph.bond) & (graph.bond <= 1)))
        self.assertEqual(events.mutant_wins, 1)
        np.testing.assert_array_equal(graph.pair[0], [1, 3])
        self.assertGreater(graph.theta[0, -1], 0.5)
        self.assertFalse(graph.active[challenger])
        self.assertEqual(graph.pair[challenger, 0], -1)

    def test_perfect_linear_incumbent_survives_trial(self):
        graph = GraphV2(self.sources, 9, phase=False)
        graph.theta[0, 0] = 0.5
        self._split(graph)
        baseline_id = graph.lineage[0]
        x, y = self.zero.copy(), self.zero.copy()
        x[:3] = [0.5, 1, -1]
        y[0] = 0.25
        for _ in range(graph.rules.trial):
            events = graph.observe(x, y, graph.forecast(x))
        self.assertEqual(events.mutant_wins, 0)
        self.assertEqual(events.retired, 1)
        self.assertEqual(graph.lineage[0], baseline_id)
        self.assertEqual(graph.pair[0, 0], -1)

    def test_pruning_a_prerequisite_clears_product(self):
        graph = GraphV2(self.sources, 9, mitosis=False)
        graph.pair[0] = [1, 3]
        graph.bond[0, [1, 3]] = [graph.rules.detach, 0.65]
        graph.theta[0, -1] = 1
        events = graph.observe(self.zero, self.zero, graph.forecast(self.zero))
        self.assertEqual(events.pruned, 1)
        self.assertGreater(graph.bond[0, 3], 0)
        self.assertEqual(graph.pair[0, 0], -1)
        self.assertEqual(graph.theta[0, -1], 0)

    def test_benchmark_causal_freeze_and_degree_cap(self):
        rows = list(run_seed(17, sites=70, ports=64, regime_steps=32))
        self.assertEqual(len(rows), 96)
        self.assertEqual(rows[31]["regime"], "linear-a")
        self.assertEqual(rows[32]["regime"], "linear-b")
        self.assertEqual(rows[64]["regime"], "bilinear-b")
        for row in rows[:33]:
            self.assertEqual(row["thermo-graph-v2"], row["frozen"])
        for row in rows:
            self.assertTrue(all(np.isfinite(row[model]) for model in MODELS))
            for model in MODELS[:3]:
                self.assertLessEqual(row[f"{model}_edges"], 2 * row[f"{model}_nodes"])
            self.assertEqual(row["no-mitosis_product_incumbents"], 0)


if __name__ == "__main__":
    unittest.main()
