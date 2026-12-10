import unittest

import numpy as np

from benchmark_v3 import MODELS, OMEGA, plant_graph, run_seed
from tsagn import Events
from tsagn_v3 import GraphV3, wrap


class GraphV3Tests(unittest.TestCase):
    def setUp(self):
        self.n = 8
        self.sources = (np.arange(self.n)[:, None] + [1, 2]) % self.n
        self.raw = np.zeros_like(self.sources, dtype=bool)

    def test_three_levels_use_only_previous_publications(self):
        sources = self.sources.copy()
        sources[:3] = [[4, 5], [0, 6], [1, 7]]
        channels = self.raw.copy()
        channels[1:3, 0] = True
        graph = GraphV3(sources, channels, 7, phase=False, mitosis=False)
        graph.bond[:3] = 1
        graph.pair[:3] = [0, 1]
        graph.theta[:3, -1] = 1

        x = np.array([0, 0, 0, 0, 0.5, -0.8, 0.6, 0.7])
        at_zero = graph.forecast(x)
        np.testing.assert_allclose(at_zero.own[:3], [-0.4, 0, 0])
        graph.publish(at_zero)
        at_zero.own[0] = 0.9

        x[4:7] = [0.2, 0.3, 0.7]
        at_one = graph.forecast(x)
        np.testing.assert_allclose(at_one.own[:3], [0.06, -0.28, 0])
        graph.publish(at_one)

        x[7] = -0.5
        at_two = graph.forecast(x)
        self.assertAlmostEqual(at_two.own[2], 0.14)

    def test_shadow_challenger_never_replaces_current_publication(self):
        graph = GraphV3(self.sources, self.raw, 7, phase=False)
        graph.active[self.n] = True
        graph.trial_left[0] = 1
        graph.theta[self.n, 0] = 1
        graph.theta[0, 0] = -1
        target = np.ones(self.n)
        forecast = graph.forecast(target)
        events = graph.observe(target, target, forecast)
        self.assertEqual(events.mutant_wins, 1)
        self.assertAlmostEqual(graph.published[0], -1)
        self.assertAlmostEqual(graph.forecast(target).own[0], 1)

    def test_quiet_damping_real_carrier_gain_and_release(self):
        graph = GraphV3(self.sources, self.raw, 7, mitosis=False)
        graph.bond[0, 0] = 0.8
        graph.theta[0, 1] = 1
        x = np.ones(self.n)
        for _ in range(90):
            graph.advance_phase()
        self.assertLess(np.max(np.abs(graph.omega)), 1e-9)
        self.assertLess(np.max(np.abs(graph.phase[graph.active])), 1e-8)
        self.assertAlmostEqual(graph.forecast(x).own[0], 0.8)

        carrier = np.zeros((self.n, 2))
        for tick in range(120):
            angle = 0.8 + OMEGA * tick
            carrier[1] = [np.cos(angle), np.sin(angle)]
            graph.advance_phase(carrier)
        self.assertTrue(graph.locked[1])
        self.assertFalse(graph.locked[0])
        self.assertAlmostEqual(graph.omega[1], OMEGA, places=9)
        self.assertAlmostEqual(wrap(graph.phase[1] - angle), 0, places=8)
        self.assertAlmostEqual(graph.forecast(x).own[0], 0.8 * np.cos(angle), places=8)

        for _ in range(90):
            graph.advance_phase()
        self.assertFalse(graph.locked.any())
        self.assertLess(np.max(np.abs(graph.omega)), 1e-9)
        self.assertAlmostEqual(graph.forecast(x).own[0], 0.8)

    def test_incoherent_phase_differences_do_not_sustain_frequency(self):
        graph = GraphV3(self.sources, self.raw, 7)
        carrier = np.zeros((self.n, 2))
        locked_ticks = 0
        for tick in range(100):
            carrier[0, 0] = (-1) ** (tick // 2)
            graph.advance_phase(carrier)
            locked_ticks += int(graph.locked[0])
        self.assertEqual(locked_ticks, 0)
        self.assertLess(abs(graph.omega[0]), 1e-10)

    def test_anchor_scout_can_find_marginally_invisible_product(self):
        sources = (np.arange(self.n)[:, None] + [1, 2, 3, 4]) % self.n
        graph = GraphV3(sources, np.zeros_like(sources, dtype=bool), 7, phase=False)
        graph.bond[0, 0] = 0.8
        graph.cross[0, 1] = 0.5  # A decoy outranks the partner on marginal evidence.
        graph.power[0] = 1
        for tick in range(80):
            a, b = [(-1, -1), (-1, 1), (1, -1), (1, 1)][tick % 4]
            x, y = np.zeros(self.n), np.zeros(self.n)
            x[[1, 3]] = [a, b]
            y[0] = 0.8 * a * b
            forecast = graph.forecast(x)
            graph._scout(forecast, y, graph.theta[forecast.rows], graph.bond[forecast.rows])

        graph.wait[0] = 0
        graph.heat[0] = 0.4
        events = Events()
        graph._divide_and_select(np.zeros(self.n), events)
        self.assertEqual(events.splits, 1)
        np.testing.assert_array_equal(graph.pair[self.n], [0, 2])
        self.assertAlmostEqual(graph.theta[self.n, -1], 0.79, places=2)
        self.assertEqual(graph.trial_left[0], 24)

    def test_benchmark_layout_bounds_and_controls(self):
        rng = np.random.default_rng(19)
        plant = plant_graph(70, 64, rng)
        self.assertTrue(np.all(plant.forecast_ports.sum(axis=1) == 32))
        for i, sources, types, truth in zip(range(70), plant.sources, plant.forecast_ports, plant.raw_truth):
            self.assertEqual(len(set(sources)), 64)
            self.assertNotIn(i, sources)
            self.assertTrue(set(truth) <= set(sources[~types]))
        for i, upstream in zip(plant.readout, plant.upstream):
            self.assertIn(upstream, plant.sources[i, plant.forecast_ports[i]])

        rows = list(run_seed(19, sites=70, ports=64, regime_steps=20))
        self.assertEqual(len(rows), 60)
        self.assertEqual([rows[t]["regime"] for t in (0, 20, 40)], ["linear", "hierarchical", "carrier"])
        self.assertTrue(all(r["thermo-graph-v3"] == r["frozen"] for r in rows[:20]))
        for row in rows:
            self.assertTrue(all(np.isfinite(row[model]) and 0 <= row[model] <= 4 for model in MODELS))
            self.assertLessEqual(row["edges"], 2 * row["nodes"])
            self.assertLessEqual(row["forecast_edges"], row["edges"])
        self.assertEqual(rows[-1]["carrier_lock"], 1)


if __name__ == "__main__":
    unittest.main()
