import unittest

import numpy as np

from tsagn import Graph, simulate


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.sites = 8
        self.sources = (np.arange(self.sites)[:, None] + [-1, 1]) % self.sites
        self.zero = np.zeros(self.sites)

    def test_cold_start_and_read_only_prediction(self):
        graph = Graph(self.sources, 9)
        before = graph.phase.copy()
        a = graph.forecast(np.ones(self.sites))
        b = graph.forecast(-np.ones(self.sites))
        self.assertEqual(graph.active.sum(), self.sites)
        self.assertFalse(graph.bond.any())
        np.testing.assert_array_equal(a.own, b.own)
        np.testing.assert_array_equal(graph.phase, before)
        self.assertFalse(a.features[:, 1:].any())

    def test_alignment_reduces_phase_gap_and_weak_edge_dissolves(self):
        graph = Graph(self.sources, 9, mitosis=False)
        graph.frequency[:] = 0.1
        graph.phase[:2] = [0.2, 1.2]
        graph.bond[0, 1] = 0.65  # The sender at site 1 is visible to site 0.
        graph.bond[2, 1] = 0.14
        events = graph.observe(self.zero, self.zero, graph.forecast(self.zero))
        self.assertLess(abs(graph.phase[0] - graph.phase[1]), 1)
        self.assertGreater(graph.bond[0, 1], 0)
        self.assertEqual(graph.bond[2, 1], 0)
        self.assertEqual(events.pruned, 1)
        self.assertEqual(events.added, 0)

    def test_hot_split_preserves_baseline_and_promotes_better_child(self):
        graph = Graph(self.sources, 9)
        graph.wait[:] = 1
        target = self.zero.copy()
        target[0] = 1.0
        old_id = graph.lineage[0]
        forecast = graph.forecast(self.zero)
        events = graph.observe(self.zero, target, forecast)
        challenger = self.sites
        self.assertEqual(events.splits, 1)
        self.assertEqual(graph.active.sum(), self.sites + 1)
        self.assertNotEqual(graph.lineage[0], old_id)
        self.assertNotEqual(graph.lineage[0], graph.lineage[challenger])
        self.assertAlmostEqual(np.cos(graph.phase[0] - graph.phase[challenger]), -1)
        np.testing.assert_array_equal(graph.theta[0], 0)
        challenger_id = graph.lineage[challenger]
        graph.theta[challenger, 0] = 1.0
        for _ in range(graph.rules.trial):
            events = graph.observe(target, target, graph.forecast(target))
        self.assertEqual(events.mutant_wins, 1)
        self.assertEqual(events.retired, 1)
        self.assertEqual(graph.lineage[0], challenger_id)
        self.assertFalse(graph.active[challenger])
        self.assertFalse(graph.bond[challenger].any())

    def test_rewires_and_recovers_under_a_hidden_flip(self):
        runs = simulate(sites=128, steps=360, flip=180, emit=None)
        pre = np.mean([row["graph"] for row in runs[130:180]])
        late = np.mean([row["graph"] for row in runs[-50:]])
        self.assertGreater(runs[180]["graph"], 1.5 * pre)
        self.assertEqual(runs[180]["graph"], runs[180]["frozen"])
        self.assertLess(late, 1.15 * pre)
        self.assertGreater(runs[-1]["new_share"], runs[-1]["old_share"])
        for row in runs:
            self.assertTrue(128 <= row["nodes"] <= 256)
            self.assertTrue(0 <= row["edges"] <= 2 * row["nodes"])
            self.assertTrue(np.isfinite(row["graph"]))


if __name__ == "__main__":
    unittest.main()
